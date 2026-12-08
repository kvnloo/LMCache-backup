# SPDX-License-Identifier: Apache-2.0
"""NVMe DMA engine: objects held in a GDS slab.

With the slab's io_concurrency set, the context overlaps the chunks of a
run, each on its own slot stream in whole aligned pages. The overlap design
is Dongjoo Seo's (DongDongJu), from LMCache PR #5701.

The overlap runs on the context's pipeline thread, so a request handler
only queues its runs; the request's flush reports how they ended.
"""

# Standard
from collections import deque
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass, replace
from typing import Any, Callable, cast
import queue
import threading

# Third Party
import torch

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.gpu_connector.gds_context import (
    GDSContext,
    GdsIOError,
    SlabDirection,
    deregister_gds_gpu_buffer,
    get_l1_gds_context,
    live_gds_contexts,
    register_gds_gpu_buffer,
)
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObj
from lmcache.v1.multiprocess.object_group_transfer.api import (
    BulkyTransfer,
    StepTransfer,
)
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    DMAContext,
    DMAOutcome,
    UnconfirmedDMAError,
    current_dma_contexts,
)
from lmcache.v1.multiprocess.object_group_transfer.staged_copy import run_staged_loop
from lmcache.v1.platform import stream as platform_stream
from lmcache.v1.platform import torch_dev
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.base.dma_resources import SlotStaging
import lmcache.lmcache_native as lmcache_native

logger = init_logger(__name__)

# Aligned GDS I/O needs 4 KiB; #5701 measured with 64 KiB.
STAGING_ALIGNMENT = 64 * 1024

# Slots a DMA may still use: kept, never freed.
_abandoned_slots: list[SlotStaging] = []


class NvmeDmaEngine:
    """Stages slab-backed objects with GDS reads and writes."""

    def stage(
        self,
        memory_objs: Sequence[MemoryObj],
        buffers: Sequence[torch.Tensor],
        direction: "lmcache_native.TransferDirection",
    ) -> None:
        """Queue one slab read or write per object on the current stream.

        Args:
            memory_objs: Slab-backed objects (GDSMemoryObject).
            buffers: One registered staging region per object.
            direction: H2D reads the slab into the regions, D2H writes the
                regions to the slab.
        """
        slab_direction = (
            SlabDirection.READ
            if direction == lmcache_native.TransferDirection.H2D
            else SlabDirection.WRITE
        )
        for memory_obj, buffer in zip(memory_objs, buffers, strict=True):
            slab_obj = cast(GDSMemoryObject, memory_obj)
            get_l1_gds_context(slab_obj.get_l1_manager()).transfer_async(
                slab_obj, buffer, slab_direction
            )


class _OneSlot:
    """One slot of a SlotStaging, as the staging of a one-chunk step."""

    def __init__(self, staging: SlotStaging, slot: int) -> None:
        self._staging = staging
        self._slot = slot

    def get_temp_object_group_buffer(
        self, batch_idx: int, object_group_idx: int
    ) -> torch.Tensor:
        """Flat region of one object group of the slot."""
        return self._staging.get_temp_object_group_buffer(self._slot, object_group_idx)

    def get_temp_kernel_group_buffer(
        self, batch_idx: int, kernel_group_idx: int
    ) -> torch.Tensor:
        """One kernel group of the slot, shaped for the kernel."""
        return self._staging.get_temp_kernel_group_buffer(self._slot, kernel_group_idx)

    def get_temp_staging_buffer(self, num_bytes: int) -> torch.Tensor | None:
        """None: a full chunk stages in its object group."""
        return None


@dataclass
class _Job:
    """Steps for the pipeline: the chunks of one run, or one ordered step.

    Attributes:
        steps: One chunk per step for a run; else the one ordered step.
        slab: The run's slab; None for an ordered step.
        result: Set for a caller that waits: completed when nothing of the
            job is in flight, with the error if it failed.
    """

    steps: Sequence[StepTransfer]
    slab: GDSContext | None
    result: "Future[None] | None" = None


@dataclass
class _Flush:
    """Ends a request: on_done gets how its jobs ended."""

    on_done: Callable[[DMAOutcome], None]


@dataclass
class _Chunk:
    """A chunk whose DMA is queued on its slot stream."""

    step: StepTransfer
    slot: int
    slab: GDSContext
    request: int


_STOP = object()


class _SlotPipeline:
    """The one thread that queues on a context's slot streams and drains
    them, so each aligned stream has one owner.

    Chunks go to the slots round robin. A read is checked, then scattered
    and waited for, before its slot is reused; a write is checked. The
    window rolls on across jobs and requests: a request ends when its own
    chunks are out of the slots, while the next one's already use them.
    """

    def __init__(
        self,
        cache_context: BaseCacheContext,
        slots: SlotStaging,
        streams: list[Any],
        run_in_order: Callable[[StepTransfer], None],
        abandoned: threading.Event,
    ) -> None:
        """
        Args:
            cache_context: The cache context of the slots.
            slots: The registered slots.
            streams: The slot streams, one per overlapped chunk.
            run_in_order: Runs an ordered step on the current stream.
            abandoned: Set when a slot stream could not be drained.
        """
        self._cache_context = cache_context
        self._slots = slots
        self._streams = streams
        self._run_in_order = run_in_order
        self._abandoned = abandoned
        self._queue: "queue.Queue[object]" = queue.Queue()
        # Pipeline thread only, from here on.
        self._pending: deque[_Chunk] = deque()
        self._next_slot = 0
        # Requests are numbered in flush order; _request is the one whose
        # jobs are arriving.
        self._request = 0
        self._not_ok: dict[int, DMAOutcome] = {}
        self._flushes: deque[tuple[int, Callable[[DMAOutcome], None]]] = deque()
        self._thread = threading.Thread(
            target=self._run, name="nvme-dma-pipeline", daemon=True
        )
        self._thread.start()

    def submit(self, job: _Job) -> None:
        """Queue a job behind the earlier ones; any thread."""
        self._queue.put(job)

    def flush(self, on_done: Callable[[DMAOutcome], None]) -> None:
        """End the request: on_done is called on the pipeline thread once
        nothing of it is in flight. Later requests may be by then.

        Args:
            on_done: Gets the worst outcome of the jobs since the last flush.
        """
        self._queue.put(_Flush(on_done))

    def stop(self) -> None:
        """Finish what is queued, then end the thread; waits for it."""
        self._queue.put(_STOP)
        self._thread.join()

    def _run(self) -> None:
        with torch_dev.device(self._cache_context.device):
            while True:
                item = self._next_item()
                if item is _STOP:
                    self._attempt(self._settle)
                    self._answer_flushed()
                    return
                if isinstance(item, _Flush):
                    self._flushes.append((self._request, item.on_done))
                    self._request += 1
                else:
                    job = cast(_Job, item)
                    try:
                        self._run_job(job)
                    except BaseException as error:
                        # Keep the thread: later requests still need it.
                        logger.exception("The NVMe pipeline failed on a job")
                        self._fail(self._request)
                        if job.result is not None and not job.result.done():
                            job.result.set_exception(error)
                self._answer_flushed()

    def _next_item(self) -> object:
        """The next queued item; retires chunks while the queue is empty."""
        while True:
            try:
                return self._queue.get(block=not self._pending)
            except queue.Empty:
                self._attempt(self._retire_oldest)
                self._answer_flushed()

    def _run_job(self, job: _Job) -> None:
        if self._outcome_of(self._request) is not DMAOutcome.OK:
            # The request already failed: its later jobs are dropped.
            if job.result is not None:
                job.result.set_exception(
                    UnconfirmedDMAError("The NVMe staging slots may still be in use")
                )
            return
        if job.slab is None:
            error = self._attempt(lambda: self._run_ordered(job.steps[0]))
        else:
            slab = job.slab
            error = self._attempt(lambda: self._queue_chunks(job.steps, slab))
        if error is None and job.result is not None:
            error = self._attempt(self._settle)
        if error is not None:
            self._fail(self._request)
        if job.result is None:
            return
        if error is None:
            job.result.set_result(None)
            return
        if self._abandoned.is_set():
            unconfirmed = UnconfirmedDMAError(
                "An NVMe slot stream could not be drained"
            )
            unconfirmed.__cause__ = error
            error = unconfirmed
        # A caller that waits is a request of its own.
        self._not_ok.pop(self._request, None)
        job.result.set_exception(error)

    def _outcome_of(self, request: int) -> DMAOutcome:
        if self._abandoned.is_set():
            return DMAOutcome.UNCONFIRMED
        return self._not_ok.get(request, DMAOutcome.OK)

    def _fail(self, request: int) -> None:
        self._not_ok[request] = max(self._outcome_of(request), DMAOutcome.FAILED)

    def _answer_flushed(self) -> None:
        """Answer each flushed request that has no chunk in the slots."""
        while self._flushes and not (
            self._pending and self._pending[0].request <= self._flushes[0][0]
        ):
            request, on_done = self._flushes.popleft()
            outcome = self._outcome_of(request)
            self._not_ok.pop(request, None)
            try:
                on_done(outcome)
            except Exception:
                logger.exception("An NVMe flush callback failed")

    def _attempt(self, action: Callable[[], None]) -> BaseException | None:
        """Run action; on an error drain the window and fail every request
        with a chunk in it: their reads are lost with the drain.

        Returns:
            The error, or None.
        """
        try:
            action()
        except BaseException as error:
            logger.exception("An NVMe transfer failed")
            if not self._drain():
                self._abandoned.set()
                logger.error("An NVMe slot stream could not be drained")
            for request in {chunk.request for chunk in self._pending}:
                self._fail(request)
            self._pending.clear()
            return error
        return None

    def _queue_chunks(self, steps: Sequence[StepTransfer], slab: GDSContext) -> None:
        """Queue each chunk on the next slot stream, retiring the oldest
        chunk first when every slot is taken."""
        main = self._cache_context.stream
        waited: set[int] = set()
        for step in steps:
            if len(self._pending) == len(self._streams):
                self._retire_oldest()
                self._answer_flushed()
            slot = self._next_slot
            self._next_slot = (slot + 1) % len(self._streams)
            stream = self._streams[slot]
            if slot not in waited:
                # The job's block ids and the engine's blocks are ready
                # once the cache context's stream got here.
                stream.wait_stream(main)
                waited.add(slot)
            is_h2d = step.direction == lmcache_native.TransferDirection.H2D
            self._pending.append(_Chunk(step, slot, slab, self._request))
            view = _OneSlot(self._slots, slot)
            (region,) = step.staging_regions(view)
            with torch_dev.stream(stream):
                if not is_h2d:
                    step.launch_kernels(view, step.block_ids)
                slab.transfer_aligned_async(
                    cast(GDSMemoryObject, step.memory_objs[0]),
                    _padded(self._slots.buffer, region),
                    SlabDirection.READ if is_h2d else SlabDirection.WRITE,
                )

    def _retire_oldest(self) -> None:
        """Check the oldest chunk's I/O; scatter a read and wait for it."""
        chunk = self._pending[0]
        device = self._cache_context.device
        stream = self._streams[chunk.slot]
        chunk.slab.synchronize_and_check(device, stream)
        if chunk.step.direction == lmcache_native.TransferDirection.H2D:
            with torch_dev.stream(stream):
                chunk.step.launch_kernels(
                    _OneSlot(self._slots, chunk.slot), chunk.step.block_ids
                )
            platform_stream.synchronize_stream(device, stream)
        self._pending.popleft()

    def _settle(self) -> None:
        """Retire every chunk: nothing is in flight on return."""
        while self._pending:
            self._retire_oldest()

    def _run_ordered(self, step: StepTransfer) -> None:
        """Run a step in order on the cache context's stream, with the
        slots idle."""
        self._settle()
        with torch_dev.stream(self._cache_context.stream):
            self._run_in_order(step)

    def _drain(self) -> bool:
        """Drain the pending slot streams after a failure.

        Returns:
            False if one could not be drained.
        """
        drained = True
        for chunk in self._pending:
            try:
                chunk.slab.synchronize_and_check(
                    self._cache_context.device, self._streams[chunk.slot]
                )
            except GdsIOError:
                logger.exception("NVMe slot %d fell short", chunk.slot)
            except Exception:
                logger.exception("NVMe slot %d did not drain", chunk.slot)
                drained = False
        return drained


class NvmeDmaContext(DMAContext):
    """Slab-backed objects, staged in registered slots of its own.

    Without a live slab it holds nothing. With io_concurrency set it also
    opens slot streams and a pipeline thread that overlaps eligible runs on
    them. Inside retrieve_dma_contexts a transfer is then only queued, and
    flush reports when the request's transfers ended; outside, a transfer
    returns when nothing of it is in flight.
    """

    def __init__(
        self, engine: "NvmeDmaEngine", cache_context: BaseCacheContext
    ) -> None:
        """
        Args:
            engine: Stages the objects in order.
            cache_context: The cache context the steps fill or read.
        """
        super().__init__(engine, cache_context)
        self._slots: SlotStaging | None = None
        self._slot_streams: list[Any] = []
        self._aligned_slabs: list[GDSContext] = []
        self._pipeline: _SlotPipeline | None = None
        # A slot stream could not be drained: its DMA may still use the slots.
        self._abandoned = threading.Event()
        slabs = live_gds_contexts()
        if not slabs:
            return
        count = cache_context.max_batch_size
        slots = cache_context.allocate_dma_staging(count, STAGING_ALIGNMENT)
        self._register_slots(slots, count)
        self._slots = self._staging = slots
        aligned = [slab for slab in slabs if slab.io_concurrency]
        if aligned:
            try:
                self._open_slot_streams(
                    min(count, max(slab.io_concurrency for slab in aligned)), aligned
                )
            except BaseException:
                self.close()
                raise
        if self._slot_streams:
            self._pipeline = _SlotPipeline(
                cache_context,
                slots,
                self._slot_streams,
                super().run_step,
                self._abandoned,
            )

    def maybe_execute_bulky_transfer(self, transfer: BulkyTransfer) -> bool:
        """Overlap a run on the slot streams if every chunk can be aligned I/O.

        Inside retrieve_dma_contexts the run is queued and flush reports how
        it ended. Outside, the call returns with nothing in flight.

        Args:
            transfer: A run of slab-backed objects.

        Returns:
            False, before any I/O, if the run must be staged in order.

        Raises:
            GdsIOError: Outside retrieve_dma_contexts, if a read or write
                fell short.
            UnconfirmedDMAError: Outside retrieve_dma_contexts, if a slot
                stream could not be drained.
        """
        if self._slots is None or self._pipeline is None or self._abandoned.is_set():
            return False
        steps: list[StepTransfer] = []
        run_staged_loop(
            self._cache_context,
            transfer.block_ids_gpu,
            transfer.memory_objs,
            transfer.object_group_id,
            1,
            transfer.skip_first_n_tokens,
            transfer.direction,
            run_step=steps.append,
            chunk_range=transfer.chunk_range,
        )
        slab = self._slab_for(transfer, steps, self._slots)
        if slab is None:
            return False
        self._submit(self._pipeline, steps, slab)
        return True

    def run_step(self, step: StepTransfer) -> None:
        """Run one step in order, in the context's slots.

        With slot streams the step runs on the pipeline thread, after the
        runs queued before it: queued inside retrieve_dma_contexts, waited
        for outside.

        Raises:
            RuntimeError: If a DMA may still use the slots.
        """
        if self._abandoned.is_set():
            raise RuntimeError("The NVMe staging slots may still be in use")
        if self._pipeline is None:
            super().run_step(step)
        else:
            self._submit(self._pipeline, [step], None)

    def requests_may_overlap(self) -> bool:
        """The pipeline keeps the requests' chunks apart.

        Returns:
            True with slot streams.
        """
        return self._pipeline is not None

    def flush(self, on_done: Callable[[DMAOutcome], None]) -> None:
        """Report how the request's transfers ended.

        Args:
            on_done: Called once: on the pipeline thread when nothing of the
                request is in flight, or at once with nothing queued.
        """
        if self._pipeline is None or current_dma_contexts() is None:
            on_done(DMAOutcome.OK)
        else:
            self._pipeline.flush(on_done)

    def close(self) -> None:
        """Finish what is queued, release the slot streams, then the slots,
        unless a DMA may still use them."""
        pipeline, self._pipeline = self._pipeline, None
        if pipeline is not None:
            pipeline.stop()
        slots, self._slots = self._slots, None
        if slots is None:
            return
        drained = not self._abandoned.is_set()
        device = self._cache_context.device
        for slab in self._aligned_slabs if drained else ():
            for stream in self._slot_streams:
                try:
                    slab.deregister_aligned_stream(device, stream)
                except Exception:
                    logger.exception("Could not drain an NVMe slot stream")
                    drained = False
        self._aligned_slabs = []
        self._slot_streams = []
        if drained:
            self._deregister_slots(slots, self._cache_context.max_batch_size)
        else:
            self._abandoned.set()
            _abandoned_slots.append(slots)
            logger.error("NVMe staging slots kept: a DMA may still use them")

    def _submit(
        self,
        pipeline: _SlotPipeline,
        steps: Sequence[StepTransfer],
        slab: GDSContext | None,
    ) -> None:
        """Queue steps on the pipeline; outside retrieve_dma_contexts also
        wait for them and raise their error."""
        if current_dma_contexts() is None:
            result: "Future[None]" = Future()
            pipeline.submit(_Job(steps, slab, result))
            result.result()
            return
        # The cache context's block id buffer is restaged while these wait.
        owned: dict[int, list[torch.Tensor]] = {}
        kept = []
        for step in steps:
            ids = owned.setdefault(
                id(step.block_ids), [group.clone() for group in step.block_ids]
            )
            kept.append(replace(step, block_ids=ids))
        pipeline.submit(_Job(kept, slab))

    def _register_slots(self, slots: SlotStaging, count: int) -> None:
        """Register each slot as its own buffer, so no registered region
        spans two slots; all or none."""
        done = 0
        try:
            with torch_dev.stream(self._cache_context.stream):
                for slot in range(count):
                    register_gds_gpu_buffer(slots.slot_buffer(slot))
                    done += 1
        except BaseException:
            self._deregister_slots(slots, done)
            raise

    def _deregister_slots(self, slots: SlotStaging, count: int) -> None:
        with torch_dev.stream(self._cache_context.stream):
            for slot in range(count):
                deregister_gds_gpu_buffer(slots.slot_buffer(slot))

    def _open_slot_streams(self, count: int, slabs: list[GDSContext]) -> None:
        """Create count slot streams and register them with each slab.

        A stream a slab refuses (ValueError) turns overlap off. Any failure
        leaves no stream registered.
        """
        device = self._cache_context.device
        streams = [self._cache_context.create_dma_stream() for _ in range(count)]
        registered: list[tuple[GDSContext, Any]] = []
        try:
            for slab in slabs:
                for stream in streams:
                    slab.register_aligned_stream(device, stream)
                    registered.append((slab, stream))
        except BaseException as error:
            for slab, stream in reversed(registered):
                try:
                    slab.deregister_aligned_stream(device, stream)
                except Exception:
                    logger.exception("Could not release an NVMe slot stream")
            if not isinstance(error, ValueError):
                raise
            logger.warning("NVMe transfers stay in order: %s", error)
            return
        self._aligned_slabs = slabs
        self._slot_streams = streams

    def _slab_for(
        self,
        transfer: BulkyTransfer,
        steps: Sequence[StepTransfer],
        slots: SlotStaging,
    ) -> GDSContext | None:
        """Return the one slab of the steps' objects if the run can overlap."""
        objs = [obj for step in steps for obj in step.memory_objs]
        if len(objs) != len(steps) or not steps:
            return None
        if not all(isinstance(obj, GDSMemoryObject) for obj in objs):
            return None
        owners = {obj.get_l1_manager() for obj in objs}
        slab = get_l1_gds_context(owners.pop())
        if owners or slab not in self._aligned_slabs:
            return None
        view = _OneSlot(slots, 0)
        for step, obj in zip(steps, objs, strict=True):
            (region,) = step.staging_regions(view)
            if obj.get_size() != region.numel() or not slab.supports_aligned_transfer(
                cast(GDSMemoryObject, obj)
            ):
                return None
        if transfer.direction == lmcache_native.TransferDirection.H2D:
            end = transfer.chunk_range[1]
            if not _destinations_are_distinct(
                self._cache_context,
                transfer.block_ids_host,
                transfer.object_group_id,
                end - len(steps),
                end,
            ):
                return None
        return slab


def _padded(buffer: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """The region rounded up to a page, inside buffer."""
    start = region.data_ptr() - buffer.data_ptr()
    return buffer[start : start - (-region.numel() // 4096) * 4096]


def _destinations_are_distinct(
    cache_context: BaseCacheContext,
    block_ids_host: Sequence[Sequence[int]],
    object_group_id: int,
    first: int,
    end: int,
) -> bool:
    """Whether chunks first to end write disjoint blocks, so their scatters
    may run in any order. False if the host block ids are unknown."""
    if not block_ids_host:
        return False
    chunk_size = cache_context.lmcache_tokens_per_chunk
    manager = cache_context.kv_layer_groups_manager
    for group in manager.object_groups[object_group_id].kernel_group_indices:
        window = min(chunk_size, manager.get_subchunk_sw_size_tokens(group))
        blocks = cache_context.calculate_num_blocks(window, group)
        destinations = block_ids_host[group][first * blocks : end * blocks]
        if len(destinations) != len(set(destinations)):
            return False
    return True
