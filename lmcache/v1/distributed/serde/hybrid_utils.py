# SPDX-License-Identifier: Apache-2.0
"""Helpers for hybrid (attention + recurrent-state) serde codecs.

Includes verbatim raw-byte passthrough and opt-in CPU per-row-128 symmetric
INT8 compression for FP32 Mamba/GDN recurrent state (SSM).
"""

# Standard
from collections.abc import Sequence
import math

# Third Party
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc
from lmcache.v1.memory_management import MemoryObj

_MAMBA_INT8_GROUP = 128


def is_recurrent_state_layout(
    shapes: Sequence[torch.Size],
    dtypes: Sequence[torch.dtype],
) -> bool:
    """Return True for single-slot 4-D recurrent-state objects (e.g., Mamba/GDN).

    SGLang registers recurrent state (conv + SSM) as single-slot 4-D planes
    ``[1, num_layers, 1, elements]`` (often packed into a multi-tensor
    ``MemoryObj`` with mixed BF16 + FP32 dtypes). Attention KV objects have
    ``num_tokens > 1`` along axis 2.
    """
    if not shapes or len(shapes) != len(dtypes):
        return False
    return all(len(shape) == 4 and int(shape[2]) == 1 for shape in shapes)


def memory_obj_is_recurrent_state(obj: MemoryObj) -> bool:
    """Check whether ``obj`` carries a recurrent-state layout without accessing
    ``.tensor`` (which fails on multi-tensor ``TensorMemoryObj`` instances)."""
    get_shapes = getattr(obj, "get_shapes", None)
    get_dtypes = getattr(obj, "get_dtypes", None)
    if not callable(get_shapes) or not callable(get_dtypes):
        return False
    return is_recurrent_state_layout(get_shapes(), get_dtypes())


def is_mamba_conv_ssm_layout(
    shapes: Sequence[torch.Size],
    dtypes: Sequence[torch.dtype],
) -> bool:
    """Return True for 2-tensor Mamba/GDN state ``[conv, ssm_fp32]`` whose FP32
    SSM payload is divisible by ``_MAMBA_INT8_GROUP`` (128)."""
    if len(shapes) != 2 or len(dtypes) != 2:
        return False
    if not is_recurrent_state_layout(shapes, dtypes):
        return False
    if dtypes[1] != torch.float32:
        return False
    n_ssm = math.prod(int(dim) for dim in shapes[1])
    return n_ssm > 0 and n_ssm % _MAMBA_INT8_GROUP == 0


def raw_layout_nbytes(layout_desc: MemoryLayoutDesc) -> int:
    """Exact uncompressed byte count across all tensors in ``layout_desc``."""
    total = 0
    for shape, dtype in zip(layout_desc.shapes, layout_desc.dtypes, strict=True):
        total += math.prod(int(dim) for dim in shape) * dtype.itemsize
    return total


def estimate_recurrent_state_size(
    layout_desc: MemoryLayoutDesc,
    *,
    mamba_int8: bool = False,
) -> int:
    """Return serialized byte size for a recurrent-state ``MemoryLayoutDesc``.

    When ``mamba_int8`` is enabled and ``layout_desc`` matches
    ``[conv, ssm_fp32]``, returns exact bytes for verbatim conv + 1-byte INT8
    SSM elements + 1 FP32 scale per 128-element row (~3.64x smaller for
    Qwen3.6 GDN checkpoints). Otherwise returns uncompressed bytes.
    """
    if mamba_int8 and is_mamba_conv_ssm_layout(layout_desc.shapes, layout_desc.dtypes):
        conv_bytes = (
            math.prod(int(dim) for dim in layout_desc.shapes[0])
            * layout_desc.dtypes[0].itemsize
        )
        n_ssm = math.prod(int(dim) for dim in layout_desc.shapes[1])
        n_rows = n_ssm // _MAMBA_INT8_GROUP
        return conv_bytes + n_ssm + n_rows * 4
    return raw_layout_nbytes(layout_desc)


def _raw_uint8_view(obj: MemoryObj, *, logical_only: bool) -> torch.Tensor:
    raw = getattr(obj, "raw_data", None)
    if isinstance(raw, torch.Tensor):
        flat = raw.view(torch.uint8).flatten()
        if logical_only:
            return flat[: obj.get_size()]
        return flat
    tensor = obj.tensor
    if tensor is None:
        raise ValueError("Serde passthrough requires raw_data or tensor")
    return tensor.contiguous().view(torch.uint8).flatten()


def serialize_raw_passthrough(src: MemoryObj, dst: MemoryObj) -> int:
    """Copy ``src``'s raw logical bytes verbatim into ``dst``."""
    src_bytes = _raw_uint8_view(src, logical_only=True)
    dst_bytes = _raw_uint8_view(dst, logical_only=False)
    n_bytes = src_bytes.numel()
    if dst_bytes.numel() < n_bytes:
        raise ValueError(
            f"Destination buffer too small: got {dst_bytes.numel()} bytes, "
            f"need {n_bytes}"
        )
    dst_bytes[:n_bytes].copy_(src_bytes)
    return n_bytes


def deserialize_raw_passthrough(src: MemoryObj, dst: MemoryObj) -> None:
    """Restore ``dst``'s raw logical bytes verbatim from ``src``."""
    src_bytes = _raw_uint8_view(src, logical_only=False)
    dst_bytes = _raw_uint8_view(dst, logical_only=True)
    n_bytes = dst_bytes.numel()
    if src_bytes.numel() < n_bytes:
        raise ValueError(
            f"Source buffer too small: got {src_bytes.numel()} bytes, need {n_bytes}"
        )
    dst_bytes.copy_(src_bytes[:n_bytes])


def serialize_recurrent_state(
    src: MemoryObj,
    dst: MemoryObj,
    *,
    mamba_int8: bool = False,
) -> int:
    """Serialize a recurrent-state object verbatim or with CPU per-row-128 INT8.

    Quantization runs unconditionally on CPU so recurrent-state workers never
    contend with GPU-accelerated attention codecs (e.g., TurboQuant).
    """
    shapes = src.get_shapes()
    dtypes = src.get_dtypes()
    if not (mamba_int8 and is_mamba_conv_ssm_layout(shapes, dtypes)):
        return serialize_raw_passthrough(src, dst)

    src_bytes = _raw_uint8_view(src, logical_only=True)
    dst_bytes = _raw_uint8_view(dst, logical_only=False)
    conv_bytes = math.prod(int(dim) for dim in shapes[0]) * dtypes[0].itemsize
    n_ssm = math.prod(int(dim) for dim in shapes[1])
    ssm_bytes = n_ssm * 4
    n_rows = n_ssm // _MAMBA_INT8_GROUP
    out_bytes = conv_bytes + n_ssm + n_rows * 4

    if src_bytes.numel() < conv_bytes + ssm_bytes:
        raise ValueError(
            f"Source recurrent buffer too small: got {src_bytes.numel()} bytes, "
            f"need {conv_bytes + ssm_bytes}"
        )
    if dst_bytes.numel() < out_bytes:
        raise ValueError(
            f"Destination buffer too small: got {dst_bytes.numel()} bytes, "
            f"need {out_bytes}"
        )

    dst_bytes[:conv_bytes].copy_(src_bytes[:conv_bytes])
    ssm = (
        src_bytes[conv_bytes : conv_bytes + ssm_bytes]
        .view(torch.float32)
        .view(n_rows, _MAMBA_INT8_GROUP)
    )
    scales = (ssm.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-12)
    q_bytes = (
        torch.round(ssm / scales)
        .clamp(-127.0, 127.0)
        .to(torch.int8)
        .view(torch.uint8)
        .flatten()
    )
    scale_bytes = scales.squeeze(1).contiguous().view(torch.uint8).flatten()
    dst_bytes[conv_bytes : conv_bytes + n_ssm].copy_(q_bytes)
    dst_bytes[conv_bytes + n_ssm : out_bytes].copy_(scale_bytes)
    return out_bytes


def deserialize_recurrent_state(
    src: MemoryObj,
    dst: MemoryObj,
    *,
    mamba_int8: bool = False,
) -> None:
    """Restore a recurrent-state object from raw bytes or CPU per-row-128 INT8."""
    shapes = dst.get_shapes()
    dtypes = dst.get_dtypes()
    if not (mamba_int8 and is_mamba_conv_ssm_layout(shapes, dtypes)):
        deserialize_raw_passthrough(src, dst)
        return

    src_bytes = _raw_uint8_view(src, logical_only=False)
    dst_bytes = _raw_uint8_view(dst, logical_only=True)
    conv_bytes = math.prod(int(dim) for dim in shapes[0]) * dtypes[0].itemsize
    n_ssm = math.prod(int(dim) for dim in shapes[1])
    ssm_bytes = n_ssm * 4
    n_rows = n_ssm // _MAMBA_INT8_GROUP
    in_bytes = conv_bytes + n_ssm + n_rows * 4

    if src_bytes.numel() < in_bytes:
        raise ValueError(
            f"Source buffer too small: got {src_bytes.numel()} bytes, need {in_bytes}"
        )
    if dst_bytes.numel() < conv_bytes + ssm_bytes:
        raise ValueError(
            f"Destination recurrent buffer too small: got {dst_bytes.numel()} bytes, "
            f"need {conv_bytes + ssm_bytes}"
        )

    dst_bytes[:conv_bytes].copy_(src_bytes[:conv_bytes])
    q = (
        src_bytes[conv_bytes : conv_bytes + n_ssm]
        .view(torch.int8)
        .view(n_rows, _MAMBA_INT8_GROUP)
    )
    scales = (
        src_bytes[conv_bytes + n_ssm : in_bytes].view(torch.float32).view(n_rows, 1)
    )
    ssm = (q.to(torch.float32) * scales).contiguous().view(torch.uint8).flatten()
    dst_bytes[conv_bytes : conv_bytes + ssm_bytes].copy_(ssm)
