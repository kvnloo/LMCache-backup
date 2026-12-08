# SPDX-License-Identifier: Apache-2.0
"""Tests for L1 write-back holds (issue #5350).

A key written to L1 must not be evictable before the StoreController has
reserved it for the L2 store; otherwise eviction silently drops data that was
never written back. CPU-only: uses a real L1Manager and MockL2Adapter.
"""

# Standard
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.lmcache_native import TTLLock
from lmcache.v1.distributed.api import (
    UNFULL_CHUNK_ATTRIBUTE,
    MemoryLayoutDesc,
    ObjectKey,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import (
    EvictionAction,
    EvictionDestination,
    L1ManagerListener,
)
from lmcache.v1.distributed.l1_manager import DramL1Manager as L1Manager
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2Adapter,
    MockL2AdapterConfig,
)
from lmcache.v1.distributed.storage_controllers.eviction_controller import (
    L1EvictionController,
)
from lmcache.v1.distributed.storage_controllers.store_controller import (
    StoreController,
    StoreListener,
)
from lmcache.v1.distributed.storage_controllers.store_policy import (
    DefaultStorePolicy,
)
from lmcache.v1.distributed.storage_controllers.utils import L2AdapterDescriptor

_LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([100, 2, 512])], dtypes=[torch.bfloat16])


class _RecordingListener(L1ManagerListener):
    def __init__(self) -> None:
        self.written: list[ObjectKey] = []
        self.reserved_write: list[ObjectKey] = []
        self.read_finished: list[ObjectKey] = []
        # The hold of each key's latest write.
        self.holds: dict[ObjectKey, TTLLock] = {}

    def on_l1_keys_reserved_read(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_read_finished(self, keys: list[ObjectKey]) -> None:
        self.read_finished.extend(keys)

    def on_l1_keys_reserved_write(self, keys: list[ObjectKey]) -> None:
        self.reserved_write.extend(keys)

    def on_l1_keys_write_finished(self, keys: list[ObjectKey]) -> None:
        self.written.extend(keys)

    def on_l1_keys_write_held(
        self, keys: list[ObjectKey], holds: list[TTLLock]
    ) -> None:
        self.holds.update(zip(keys, holds, strict=True))
        self.on_l1_keys_write_finished(keys)

    def on_l1_keys_finish_write_and_reserve_read(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_deleted_by_manager(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_accessed(self, keys: list[ObjectKey]) -> None:
        pass


def _key(chunk_id: int) -> ObjectKey:
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name="test_model",
        kv_rank=0,
    )


def _write(
    l1_manager: L1Manager, keys: list[ObjectKey], temporary: bool = False
) -> None:
    results = l1_manager.reserve_write(
        keys=keys, is_temporary=[temporary] * len(keys), layout_desc=_LAYOUT
    )
    assert all(err == L1Error.SUCCESS for err, _ in results.values())
    l1_manager.finish_write(keys)


def _evict(l1_manager: L1Manager, keys: list[ObjectKey]) -> None:
    """Evict like L1EvictionController: filter by eligibility, then delete."""
    l1_manager.delete([k for k in keys if l1_manager.is_key_evictable(k)])


def _release(
    l1_manager: L1Manager, listener: _RecordingListener, keys: list[ObjectKey]
) -> None:
    """Hand back the holds ``listener`` was given for ``keys``."""
    l1_manager.release_write_back_holds([listener.holds[key] for key in keys])


def _wait_for(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def l1_manager():
    config = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=32 * 1024 * 1024,
            use_lazy=False,
            init_size_in_bytes=32 * 1024 * 1024,
            align_bytes=0x1000,
        ),
        write_ttl_seconds=600,
        read_ttl_seconds=300,
    )
    mgr = L1Manager(config)
    yield mgr
    mgr.close()


@pytest.fixture
def short_write_ttl_l1_manager():
    """An L1 manager whose write reservations expire after one second."""
    config = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=32 * 1024 * 1024,
            use_lazy=False,
            init_size_in_bytes=32 * 1024 * 1024,
            align_bytes=0x1000,
        ),
        write_ttl_seconds=1,
        read_ttl_seconds=300,
    )
    mgr = L1Manager(config)
    yield mgr
    mgr.close()


class TestWriteBackHold:
    def test_written_key_is_held_until_released(self, l1_manager):
        listener = _RecordingListener()
        l1_manager.register_write_back_listener(listener)
        key = _key(1)

        _write(l1_manager, [key])

        assert listener.written == [key]
        assert not l1_manager.is_key_evictable(key)
        _evict(l1_manager, [key])
        assert l1_manager.get_object_state(key) is not None

        _release(l1_manager, listener, [key])

        assert l1_manager.is_key_evictable(key)
        assert listener.read_finished == []
        assert l1_manager.report_status()["read_locked_count"] == 0

    def test_explicit_delete_ignores_hold(self, l1_manager):
        listener = _RecordingListener()
        l1_manager.register_write_back_listener(listener)
        key = _key(5)
        _write(l1_manager, [key])

        assert l1_manager.delete([key])[key] == L1Error.SUCCESS
        _release(l1_manager, listener, [key])

    def test_plain_listener_takes_no_hold(self, l1_manager):
        l1_manager.register_listener(_RecordingListener())
        key = _key(2)

        _write(l1_manager, [key])

        assert l1_manager.is_key_evictable(key)

    def test_temporary_key_takes_no_hold(self, l1_manager):
        listener = _RecordingListener()
        l1_manager.register_write_back_listener(listener)
        key = _key(3)

        _write(l1_manager, [key], temporary=True)

        assert listener.written == []
        assert l1_manager.is_key_evictable(key)

    def test_each_write_back_listener_gets_its_own_hold(self, l1_manager):
        first, second = _RecordingListener(), _RecordingListener()
        l1_manager.register_write_back_listener(first)
        l1_manager.register_write_back_listener(second)
        key = _key(14)
        _write(l1_manager, [key])

        assert first.holds[key] is not second.holds[key]

    def test_releasing_twice_does_not_free_another_listeners_hold(self, l1_manager):
        first, second = _RecordingListener(), _RecordingListener()
        l1_manager.register_write_back_listener(first)
        l1_manager.register_write_back_listener(second)
        key = _key(15)
        _write(l1_manager, [key])

        _release(l1_manager, first, [key])
        _release(l1_manager, first, [key])
        assert not l1_manager.is_key_evictable(key)
        assert l1_manager.delete([key], evicting=True)[key] == L1Error.KEY_IS_LOCKED

        _release(l1_manager, second, [key])
        assert l1_manager.is_key_evictable(key)

    def test_a_listener_may_release_a_hold_from_its_own_callback(self, l1_manager):
        """A listener that decides not to wait for a key releases it at once;
        that happens inside ``finish_write``, under the manager lock."""

        class _Releasing(_RecordingListener):
            def on_l1_keys_write_held(self, keys, holds):
                super().on_l1_keys_write_held(keys, holds)
                l1_manager.release_write_back_holds(holds)

        listener = _Releasing()
        l1_manager.register_write_back_listener(listener)
        key = _key(16)
        writer = threading.Thread(target=_write, args=(l1_manager, [key]), daemon=True)
        writer.start()
        writer.join(timeout=5)

        assert not writer.is_alive(), "finish_write deadlocked in the callback"
        assert l1_manager.is_key_evictable(key)

    @pytest.mark.parametrize(
        "order", ["plain-then-write-back", "write-back-twice", "write-back-then-plain"]
    )
    def test_a_listener_registered_twice_gets_one_callback_and_one_hold(
        self, l1_manager, order
    ):
        listener = _RecordingListener()
        if order == "plain-then-write-back":
            l1_manager.register_listener(listener)
            l1_manager.register_write_back_listener(listener)
        elif order == "write-back-twice":
            l1_manager.register_write_back_listener(listener)
            l1_manager.register_write_back_listener(listener)
        else:
            l1_manager.register_write_back_listener(listener)
            l1_manager.register_listener(listener)
        key = _key(17)

        _write(l1_manager, [key])  # IndexError after admission before the fix

        assert listener.written == [key]
        assert listener.reserved_write == [key]  # notified once, not twice
        assert not l1_manager.is_key_evictable(key)
        _release(l1_manager, listener, [key])
        assert l1_manager.is_key_evictable(key)

        # One unregister ends every notification.
        l1_manager.unregister_listener(listener)
        _write(l1_manager, [_key(18)])
        assert listener.written == [key]
        assert listener.reserved_write == [key]

    def test_release_twice_is_a_no_op(self, l1_manager):
        listener = _RecordingListener()
        l1_manager.register_write_back_listener(listener)
        key = _key(4)
        _write(l1_manager, [key])

        _release(l1_manager, listener, [key])
        _release(l1_manager, listener, [key])

        assert l1_manager.is_key_evictable(key)
        assert l1_manager.report_status()["read_locked_count"] == 0

    def test_unregistered_listener_takes_no_hold(self, l1_manager):
        """After ``unregister_listener`` nothing will release a hold for the
        listener, so later writes must not take one."""
        listener = _RecordingListener()
        l1_manager.register_write_back_listener(listener)
        l1_manager.unregister_listener(listener)
        key = _key(6)

        _write(l1_manager, [key])

        assert listener.written == []
        assert l1_manager.is_key_evictable(key)

    def test_release_is_tied_to_the_write_it_was_taken_for(self, l1_manager):
        """The loop releases a key after popping its notification. If the key
        was deleted and written again in between, the old write's hold must
        not unlock the new object: it stays held until its own release."""
        listener = _RecordingListener()
        l1_manager.register_write_back_listener(listener)
        key = _key(7)
        _write(l1_manager, [key])
        first_hold = listener.holds[key]
        l1_manager.delete([key])
        _write(l1_manager, [key])
        assert listener.holds[key] is not first_hold

        l1_manager.release_write_back_holds([first_hold])

        assert not l1_manager.is_key_evictable(key)
        _release(l1_manager, listener, [key])
        assert l1_manager.is_key_evictable(key)

    def test_held_key_is_not_evictable_through_another_tags_expired_staging(
        self, short_write_ttl_l1_manager
    ):
        """Another tag's expired reservation for a resident key makes the key
        evictable, and reclaiming it deletes the resident object as well:
        ``delete()`` ignores holds. A held key must stay out of reach."""
        l1_manager = short_write_ttl_l1_manager
        l1_manager.register_write_back_listener(_RecordingListener())
        key = _key(8)
        _write(l1_manager, [key])
        staged = l1_manager.reserve_write(
            [key], [False], _LAYOUT, tag="other", allow_resident=True
        )
        assert staged[key][0] == L1Error.SUCCESS
        assert _wait_for(
            lambda: not l1_manager._staging[key]["other"].write_lock.is_locked()
        )

        assert not l1_manager.is_key_evictable(key)
        _evict(l1_manager, [key])

        assert l1_manager.get_object_state(key) is not None

    def test_eviction_delete_rechecks_the_hold_under_the_lock(self, l1_manager):
        """``is_key_evictable`` runs without the manager lock, so a key can be
        picked just before its hold is installed. The eviction delete must
        reject it; an explicit delete still removes it."""
        listener = _RecordingListener()
        l1_manager.register_write_back_listener(listener)
        key = _key(9)
        _write(l1_manager, [key])

        # A stale candidate: no is_key_evictable() call after the write.
        assert l1_manager.delete([key], evicting=True)[key] == L1Error.KEY_IS_LOCKED
        assert l1_manager.get_object_state(key) is not None

        _release(l1_manager, listener, [key])
        assert l1_manager.delete([key], evicting=True)[key] == L1Error.SUCCESS

    def test_eviction_delete_of_a_held_key_keeps_explicit_delete_working(
        self, l1_manager
    ):
        l1_manager.register_write_back_listener(_RecordingListener())
        key = _key(10)
        _write(l1_manager, [key])
        assert l1_manager.delete([key], evicting=True)[key] == L1Error.KEY_IS_LOCKED
        assert l1_manager.delete([key])[key] == L1Error.SUCCESS

    def test_entry_is_published_with_its_hold(self, l1_manager):
        """The lock-free ``is_key_evictable`` reads ``_objects`` first: an
        entry must never be visible there before its hold is installed."""
        seen: list[bool] = []

        class _Spy(dict):
            def __setitem__(self, key, entry):
                seen.append(bool(entry.write_back_holds))
                super().__setitem__(key, entry)

        l1_manager.register_write_back_listener(_RecordingListener())
        l1_manager._objects = _Spy(l1_manager._objects)
        _write(l1_manager, [_key(11)])
        assert seen == [True]

    def test_eviction_controller_keeps_held_keys(self, l1_manager):
        listener = _RecordingListener()
        l1_manager.register_write_back_listener(listener)
        held, free = _key(12), _key(13)
        _write(l1_manager, [held, free])
        _release(l1_manager, listener, [free])
        controller = L1EvictionController(
            l1_manager=l1_manager,
            eviction_config=EvictionConfig(eviction_policy="noop"),
        )
        controller.execute_eviction_action(
            EvictionAction(destination=EvictionDestination.DISCARD, keys=[held, free])
        )
        assert l1_manager.get_object_state(held) is not None
        assert l1_manager.get_object_state(free) is None


class TestStoreControllerEvictionRace:
    def test_key_evicted_before_store_loop_runs_still_reaches_l2(self, l1_manager):
        adapter = MockL2Adapter(
            MockL2AdapterConfig(max_size_gb=0.1, mock_bandwidth_gb=10.0)
        )
        descriptor = L2AdapterDescriptor(
            index=0, config=MockL2AdapterConfig(max_size_gb=0.1, mock_bandwidth_gb=10.0)
        )
        ctrl = StoreController(
            l1_manager=l1_manager,
            l2_adapters=[adapter],
            adapter_descriptors=[descriptor],
            policy=DefaultStorePolicy([l1_manager]),
        )
        keys = [_key(i) for i in range(10, 14)]
        try:
            # The store loop is not running yet, so the keys sit in its queue.
            _write(l1_manager, keys)

            # What L1EvictionController does under memory pressure.
            _evict(l1_manager, keys)

            ctrl.start()
            assert _wait_for(
                lambda: adapter.debug_get_stored_object_count() == len(keys)
            ), "keys evicted before the store loop ran never reached L2"
            assert _wait_for(
                lambda: l1_manager.report_status()["read_locked_count"] == 0
            ), "write-back holds or store read locks leaked"
        finally:
            ctrl.stop()
            adapter.close()

    def test_stop_releases_holds_of_unprocessed_keys(self, l1_manager):
        entered = threading.Event()
        unblock = threading.Event()

        class _BlockingPolicy(DefaultStorePolicy):
            def select_store_targets(self, keys, adapters):
                entered.set()
                unblock.wait(timeout=5.0)
                return super().select_store_targets(keys, adapters)

        ctrl = StoreController(
            l1_manager=l1_manager,
            l2_adapters=[],
            adapter_descriptors=[],
            policy=_BlockingPolicy([l1_manager]),
        )
        ctrl.start()
        first, queued = _key(20), _key(21)
        _write(l1_manager, [first])
        assert entered.wait(timeout=5.0)
        # The loop is busy with ``first``; ``queued`` waits in its queue.
        _write(l1_manager, [queued])

        stopper = threading.Thread(target=ctrl.stop)
        stopper.start()
        time.sleep(0.1)
        unblock.set()
        stopper.join(timeout=10.0)

        assert l1_manager.is_key_evictable(first)
        assert l1_manager.is_key_evictable(queued)


class TestStoreListenerHolds:
    def test_pending_holds_follow_their_keys(self):
        """A pop returns the holds of the writes it returns. A key deleted
        before the pop loses its hold with its write; a rewrite brings its
        own."""
        listener = StoreListener()
        k0, k1 = _key(40), _key(41)
        h0, h1, h1_again = TTLLock(300), TTLLock(300), TTLLock(300)
        listener.on_l1_keys_write_held([k0, k1], [h0, h1])
        listener.on_l1_keys_deleted_by_manager([k0, k1])
        listener.on_l1_keys_write_held([k1], [h1_again])

        written, deleted, holds = listener.pop_pending_changes_and_holds()

        assert written == [k1]
        assert deleted == [k0, k1]
        assert len(holds) == 1 and holds[0] is h1_again
        assert listener.pop_pending_changes_and_holds() == ([], [], [])
        listener.close()

    def test_l1_only_keys_take_no_hold_for_the_store_loop(self, l1_manager):
        """A key that is never stored to L2 must not wait for the store loop
        to become evictable."""
        listener = StoreListener()
        l1_manager.register_write_back_listener(listener)
        l1_only = ObjectKey(
            chunk_hash=ObjectKey.IntHash2Bytes(50),
            model_name="test_model",
            kv_rank=0,
            extra_attributes={UNFULL_CHUNK_ATTRIBUTE: True},
        )
        stored = _key(51)
        _write(l1_manager, [l1_only, stored])

        assert l1_manager.is_key_evictable(l1_only)
        assert not l1_manager.is_key_evictable(stored)
        written, _, holds = listener.pop_pending_changes_and_holds()
        assert written == [l1_only, stored]  # still reported, as before
        assert len(holds) == 1
        l1_manager.release_write_back_holds(holds)
        assert l1_manager.is_key_evictable(stored)
        l1_manager.unregister_listener(listener)
        listener.close()


class TestHoldsFollowAdapters:
    """Keys are held only while an adapter can store them."""

    @staticmethod
    def _adapter():
        config = MockL2AdapterConfig(max_size_gb=0.1, mock_bandwidth_gb=10.0)
        return MockL2Adapter(config), L2AdapterDescriptor(index=0, config=config)

    def test_a_controller_without_adapters_does_not_hold_writes(self, l1_manager):
        ctrl = StoreController(
            l1_manager=l1_manager,
            l2_adapters=[],
            adapter_descriptors=[],
            policy=DefaultStorePolicy([l1_manager]),
        )
        key = _key(50)
        ctrl.start()
        try:
            _write(l1_manager, [key])
            assert l1_manager.is_key_evictable(key)
        finally:
            ctrl.stop()

    def test_attaching_an_adapter_starts_the_holds(self, l1_manager):
        entered, unblock = threading.Event(), threading.Event()
        early, late = _key(51), _key(52)

        class _BlockingPolicy(DefaultStorePolicy):
            def select_store_targets(self, keys, adapters):
                if late in keys:
                    entered.set()
                    unblock.wait(timeout=5.0)
                return super().select_store_targets(keys, adapters)

        adapter, descriptor = self._adapter()
        ctrl = StoreController(
            l1_manager=l1_manager,
            l2_adapters=[],
            adapter_descriptors=[],
            policy=_BlockingPolicy([l1_manager]),
        )
        ctrl.start()
        try:
            _write(l1_manager, [early])
            assert l1_manager.is_key_evictable(early)

            ctrl.add_adapter(0, adapter, descriptor)
            _write(l1_manager, [late])
            assert entered.wait(timeout=5.0)
            # The loop is inside the policy, before it released the hold.
            assert not l1_manager.is_key_evictable(late)
        finally:
            unblock.set()
            ctrl.stop()
            adapter.close()

    def test_removing_the_last_adapter_stops_the_holds(self, l1_manager):
        adapter, descriptor = self._adapter()
        ctrl = StoreController(
            l1_manager=l1_manager,
            l2_adapters=[adapter],
            adapter_descriptors=[descriptor],
            policy=DefaultStorePolicy([l1_manager]),
        )
        ctrl.start()
        key = _key(53)
        try:
            assert ctrl.request_remove_adapter(0).wait(timeout=10.0)
            _write(l1_manager, [key])
            assert l1_manager.is_key_evictable(key)
        finally:
            ctrl.stop()
            adapter.close()


class TestStoreControllerStop:
    def test_stop_detaches_the_store_listener(self, l1_manager):
        """A write after ``stop()`` is neither held for the stopped controller
        nor reported to its closed notifier."""
        ctrl = StoreController(
            l1_manager=l1_manager,
            l2_adapters=[],
            adapter_descriptors=[],
            policy=DefaultStorePolicy([l1_manager]),
        )
        ctrl.start()
        ctrl.stop()
        key = _key(30)

        _write(l1_manager, [key])

        assert l1_manager.is_key_evictable(key)


class TestBudgetDeferredKeys:
    def test_keys_waiting_for_the_store_budget_are_evictable(self, l1_manager):
        """The hold ends once the loop has taken a key: keys the budget
        defers wait unlocked (#5863), so slow L2 writes cannot fill L1 with
        held keys."""
        group_bytes = 4 * _LAYOUT.shapes[0].numel() * 2  # 4 bf16 objects
        total = l1_manager.config.memory_config.size_in_bytes
        assert _wait_for(lambda: l1_manager.get_memory_usage()[1] == total)
        # About 3 s per group: the first one stays in flight below.
        cfg = MockL2AdapterConfig(
            max_size_gb=0.01, mock_bandwidth_gb=group_bytes / 3 / (1 << 30)
        )
        adapter = MockL2Adapter(cfg)
        descriptor = L2AdapterDescriptor(index=0, config=cfg)
        ctrl = StoreController(
            l1_manager=l1_manager,
            l2_adapters=[adapter],
            adapter_descriptors=[descriptor],
            policy=DefaultStorePolicy([l1_manager]),
            # store budget = trigger_watermark * (1 - eviction_ratio) of L1
            eviction_config=EvictionConfig(
                eviction_policy="LRU",
                trigger_watermark=0.5,
                eviction_ratio=1 - 2 * 0.5 * group_bytes / total,
            ),
        )
        ctrl.start()
        groups = [[_key(100 + g * 4 + i) for i in range(4)] for g in range(2)]
        try:
            for keys in groups:
                _write(l1_manager, keys)
                assert _wait_for(
                    lambda: ctrl.report_status()["pending_keys_count"] == 0
                )
            assert _wait_for(
                lambda: (
                    ctrl.report_status()["queued_keys_count"] == 4
                    and ctrl.report_status()["in_flight_task_count"] == 1
                )
            )
            assert all(l1_manager.is_key_evictable(k) for k in groups[1])
            assert not any(l1_manager.is_key_evictable(k) for k in groups[0])
        finally:
            ctrl.stop()
            adapter.close()
