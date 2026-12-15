# SPDX-License-Identifier: Apache-2.0
"""Exercise eager DRAM L1 before any tensor operation can bind a context."""

# Standard
import subprocess
import sys

# Third Party
import pytest
import torch

pytestmark = pytest.mark.npu


def _exercise(mode: str) -> None:
    # Standard
    from concurrent.futures import ThreadPoolExecutor
    from time import perf_counter

    # First Party
    from lmcache.v1.distributed.config import L1MemoryManagerConfig
    from lmcache.v1.distributed.memory_manager.l1_memory_manager import L1MemoryManager
    import lmcache.npu_ops as ops

    print("native:", ops.__file__, flush=True)
    config = L1MemoryManagerConfig(
        size_in_bytes=64 << 20,
        init_size_in_bytes=64 << 20,
        use_lazy=mode == "lazy",
        shm_name="",
    )

    def allocate_twice():
        for _ in range(2):
            start = perf_counter()
            manager = L1MemoryManager(config)
            created = perf_counter()
            try:
                if not config.use_lazy:
                    assert manager._allocator.buffer.numel() >= config.size_in_bytes
            finally:
                manager.close()
            print(
                mode,
                "init_ms",
                (created - start) * 1000,
                "close_ms",
                (perf_counter() - created) * 1000,
                flush=True,
            )

    if mode == "worker":
        torch.npu.set_device(0)
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(allocate_twice).result()
    elif mode in ("bound", "nonzero"):
        # Third Party
        import acl

        device = int(mode == "nonzero")
        torch.npu.set_device(device)
        torch.empty(1, device=f"npu:{device}")
        context, status = acl.rt.get_context()
        assert status == 0 and context
        allocate_twice()
        assert acl.rt.get_context() == (context, 0)
        assert torch.npu.current_device() == device
    elif mode == "lazy":
        allocate_twice()
        if not config.use_lazy:
            print(
                "lazy falls back to eager: host registration is context-scoped",
                flush=True,
            )
    else:
        allocate_twice()


@pytest.mark.parametrize("mode", ["cold", "bound", "nonzero", "worker", "lazy"])
def test_npu_l1_context(mode):
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("requires NPU")
    if mode == "nonzero" and torch.npu.device_count() < 2:
        pytest.skip("requires two visible NPUs")
    # The pytest process may already have a current ACL context.
    subprocess.run([sys.executable, __file__, mode], check=True, timeout=120)


if __name__ == "__main__":
    _exercise(sys.argv[1])
