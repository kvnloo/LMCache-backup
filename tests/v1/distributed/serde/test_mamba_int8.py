# SPDX-License-Identifier: Apache-2.0
"""Unit tests for opt-in CPU per-row-128 Mamba/GDN INT8 serde compression."""

# Standard
from typing import cast

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.serde import SerdeConfig, create_serde_processor
from lmcache.v1.distributed.serde.base import Deserializer, Serializer
from lmcache.v1.distributed.serde.fp8 import (
    Fp8QuantizationDeserializer,
    Fp8QuantizationSerializer,
)
from lmcache.v1.distributed.serde.hybrid_utils import (
    deserialize_recurrent_state,
    estimate_recurrent_state_size,
    is_mamba_conv_ssm_layout,
    serialize_recurrent_state,
)
from lmcache.v1.distributed.serde.turboquant import (
    TurboQuantDeserializer,
    TurboQuantSerdeConfig,
    TurboQuantSerializer,
)
from lmcache.v1.memory_management import MemoryObj

_TEST_KEY = ObjectKey(chunk_hash=b"\x02" * 32, model_name="qwen36", kv_rank=0)


class _RecurrentObj:
    def __init__(
        self,
        raw_data: torch.Tensor,
        shapes: list[torch.Size],
        dtypes: list[torch.dtype],
    ) -> None:
        self.raw_data = raw_data
        self._shapes = shapes
        self._dtypes = dtypes
        self._size = sum(
            s.numel() * d.itemsize for s, d in zip(shapes, dtypes, strict=True)
        )

    def get_shapes(self) -> list[torch.Size]:
        return self._shapes

    def get_dtypes(self) -> list[torch.dtype]:
        return self._dtypes

    def get_size(self) -> int:
        return self._size

    @property
    def tensor(self) -> torch.Tensor:
        raise RuntimeError("multi-tensor view unsupported")


class _ByteBufObj:
    def __init__(self, raw_data: torch.Tensor) -> None:
        self.raw_data = raw_data
        self.tensor = raw_data

    def get_shapes(self) -> list[torch.Size]:
        return [torch.Size([self.raw_data.numel()])]

    def get_dtypes(self) -> list[torch.dtype]:
        return [torch.uint8]

    def get_size(self) -> int:
        return self.raw_data.numel()


def test_qwen36_gdn_exact_size_and_compression_ratio() -> None:
    """Qwen3.6 30-layer GDN checkpoint: 64,389,120 B -> 17,694,720 B (3.64x)."""
    shapes = [torch.Size([1, 30, 1, 24576]), torch.Size([1, 30, 1, 524288])]
    dtypes = [torch.bfloat16, torch.float32]
    layout = MemoryLayoutDesc(shapes=shapes, dtypes=dtypes)

    assert is_mamba_conv_ssm_layout(shapes, dtypes)
    raw_bytes = estimate_recurrent_state_size(layout, mamba_int8=False)
    int8_bytes = estimate_recurrent_state_size(layout, mamba_int8=True)
    assert raw_bytes == 64_389_120
    assert int8_bytes == 17_694_720
    assert abs(raw_bytes / int8_bytes - 3.6389) < 1e-3


def test_mamba_int8_roundtrip_accuracy_and_zero_rows() -> None:
    """Conv state is bit-exact; FP32 SSM preserves cosine > 0.9999 incl. zero rows."""
    shapes = [torch.Size([1, 4, 1, 64]), torch.Size([1, 4, 1, 512])]
    dtypes = [torch.bfloat16, torch.float32]
    layout = MemoryLayoutDesc(shapes=shapes, dtypes=dtypes)

    gen = torch.Generator().manual_seed(7)
    conv = torch.randn(shapes[0], dtype=torch.bfloat16, generator=gen)
    ssm = torch.randn(shapes[1], dtype=torch.float32, generator=gen) * 0.25
    # Include an all-zero 128-element row and a tiny-magnitude row to test clamp.
    ssm_flat = ssm.view(-1, 128)
    ssm_flat[0].zero_()
    ssm_flat[1].mul_(1e-6)
    raw = torch.cat([conv.view(torch.uint8).flatten(), ssm.view(torch.uint8).flatten()])

    n_bytes = estimate_recurrent_state_size(layout, mamba_int8=True)
    src = _RecurrentObj(raw.clone(), shapes, dtypes)
    tmp = _ByteBufObj(torch.zeros(n_bytes, dtype=torch.uint8))
    dst = _RecurrentObj(torch.zeros_like(raw), shapes, dtypes)

    written = serialize_recurrent_state(
        cast(MemoryObj, src), cast(MemoryObj, tmp), mamba_int8=True
    )
    assert written == n_bytes
    deserialize_recurrent_state(
        cast(MemoryObj, tmp), cast(MemoryObj, dst), mamba_int8=True
    )

    conv_nbytes = conv.numel() * 2
    assert torch.equal(dst.raw_data[:conv_nbytes], raw[:conv_nbytes])

    ssm_rec = dst.raw_data[conv_nbytes:].view(torch.float32).view(-1, 128)
    assert torch.equal(ssm_rec[0], torch.zeros(128))
    cos = torch.nn.functional.cosine_similarity(
        ssm.flatten(), ssm_rec.flatten(), dim=0
    ).item()
    assert cos > 0.9999, f"SSM cosine similarity too low: {cos:.6f}"
    # Max error per row <= half an INT8 quantization step (row_max / 254).
    row_max = ssm.view(-1, 128).abs().amax(dim=1).clamp(min=1e-12)
    row_err = (ssm.view(-1, 128) - ssm_rec).abs().amax(dim=1)
    assert torch.all(row_err <= row_max / 127.0 * 0.51 + 1e-6)


def test_mamba_int8_non_matching_layout_falls_back_to_verbatim() -> None:
    """Single-tensor or non-FP32 recurrent layouts safely fall back to verbatim."""
    shapes = [torch.Size([1, 4, 1, 64]), torch.Size([1, 4, 1, 256])]
    dtypes = [torch.bfloat16, torch.bfloat16]
    layout = MemoryLayoutDesc(shapes=shapes, dtypes=dtypes)
    assert not is_mamba_conv_ssm_layout(shapes, dtypes)

    raw = torch.randint(0, 256, (4 * 64 * 2 + 4 * 256 * 2,), dtype=torch.uint8)
    expected = raw.numel()
    assert estimate_recurrent_state_size(layout, mamba_int8=True) == expected

    src = _RecurrentObj(raw.clone(), shapes, dtypes)
    tmp = _ByteBufObj(torch.zeros(expected, dtype=torch.uint8))
    dst = _RecurrentObj(torch.zeros_like(raw), shapes, dtypes)
    assert (
        serialize_recurrent_state(
            cast(MemoryObj, src), cast(MemoryObj, tmp), mamba_int8=True
        )
        == expected
    )
    deserialize_recurrent_state(
        cast(MemoryObj, tmp), cast(MemoryObj, dst), mamba_int8=True
    )
    assert torch.equal(dst.raw_data, raw)


@pytest.mark.parametrize("codec", ["fp8", "turboquant"])
def test_fp8_and_turboquant_mamba_int8_integration(codec: str) -> None:
    """Both fp8 and turboquant codecs honor opt-in mamba_int8=True."""
    shapes = [torch.Size([1, 2, 1, 64]), torch.Size([1, 2, 1, 256])]
    dtypes = [torch.bfloat16, torch.float32]
    layout = MemoryLayoutDesc(shapes=shapes, dtypes=dtypes)

    conv = torch.randn(shapes[0], dtype=torch.bfloat16)
    ssm = torch.randn(shapes[1], dtype=torch.float32)
    raw = torch.cat([conv.view(torch.uint8).flatten(), ssm.view(torch.uint8).flatten()])

    serializer: Serializer
    deserializer: Deserializer
    if codec == "fp8":
        serializer = Fp8QuantizationSerializer(mamba_int8=True)
        deserializer = Fp8QuantizationDeserializer(mamba_int8=True)
    else:
        cfg = TurboQuantSerdeConfig(
            preset="turboquant_k8v4",
            head_dim=256,
            block_size=16,
            skip_first_layers=0,
            skip_last_layers=0,
            mamba_int8=True,
        )
        serializer = TurboQuantSerializer(cfg)
        deserializer = TurboQuantDeserializer(cfg)

    n_bytes = serializer.estimate_serialized_size(layout)
    assert n_bytes < raw.numel()

    src = _RecurrentObj(raw.clone(), shapes, dtypes)
    tmp = _ByteBufObj(torch.zeros(n_bytes, dtype=torch.uint8))
    dst = _RecurrentObj(torch.zeros_like(raw), shapes, dtypes)

    assert (
        serializer.serialize(cast(MemoryObj, src), cast(MemoryObj, tmp), _TEST_KEY)
        == n_bytes
    )
    deserializer.deserialize(cast(MemoryObj, tmp), cast(MemoryObj, dst), _TEST_KEY)

    conv_nbytes = conv.numel() * 2
    assert torch.equal(dst.raw_data[:conv_nbytes], raw[:conv_nbytes])
    ssm_rec = dst.raw_data[conv_nbytes:].view(torch.float32)
    cos = torch.nn.functional.cosine_similarity(
        ssm.flatten(), ssm_rec.flatten(), dim=0
    ).item()
    assert cos > 0.9999


@pytest.mark.parametrize(
    ("serde_type", "extra_kwargs"),
    [
        ("fp8", {"fp8_dtype": "float8_e4m3fn", "mamba_int8": True}),
        (
            "turboquant",
            {"preset": "turboquant_k8v4", "head_dim": 256, "mamba_int8": True},
        ),
    ],
)
def test_factory_creates_mamba_int8_processor(
    serde_type: str, extra_kwargs: dict[str, object]
) -> None:
    proc = create_serde_processor(SerdeConfig(type=serde_type, kwargs=extra_kwargs))
    try:
        shapes = [torch.Size([1, 2, 1, 64]), torch.Size([1, 2, 1, 256])]
        dtypes = [torch.bfloat16, torch.float32]
        layout = MemoryLayoutDesc(shapes=shapes, dtypes=dtypes)
        assert proc.estimate_serialized_size(layout) == (
            2 * 64 * 2 + 2 * 256 + (2 * 256 // 128) * 4
        )
    finally:
        proc.close()
