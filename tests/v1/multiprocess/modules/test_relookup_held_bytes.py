# SPDX-License-Identifier: Apache-2.0
"""A re-lookup of a request does not count its earlier lookup's locks against
itself.

On an APC shrink the connector re-looks-up the full prefix at once and releases
the earlier lookup's read locks only with the FREE that follows this lookup.
The prefetch admission check counts prefetch-locked bytes against the
watermark, so without ``held_bytes`` the re-lookup waits for its own locks
until the read-lock TTL (default 300 s) expires them. The held bytes are
reported per L1, so they make room only in the L1 that holds them.
"""

# Standard
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.api import MemoryLayoutDesc
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.common.utils import get_size_bytes
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    PrefetchHandle,
    PrefetchPriority,
    PrefetchResult,
)
from lmcache.v1.multiprocess.engine_context import LayoutDescEntry
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.session import SessionManager

REQUEST_ID = "req-relookup"
CHUNK_SIZE = 256
NUM_CHUNKS = 4
LAYOUT = MemoryLayoutDesc([torch.Size([CHUNK_SIZE, 8])], [torch.float16])
OBJECT_BYTES = get_size_bytes(LAYOUT.shapes, LAYOUT.dtypes)
HOLDS_PREVIOUS = {"lmcache.hint.holds_previous_lookup": True}


def _module() -> tuple[LookupModule, MagicMock]:
    token_hasher = TokenHasher(chunk_size=CHUNK_SIZE)
    ctx = MagicMock()
    ctx.event_bus.has_subscribers.return_value = False
    registration = LayoutDescEntry(
        model_key=("m", 1),
        chunk_size=CHUNK_SIZE,
        token_hasher=token_hasher,
        layout_desc=LAYOUT,
        ref_count=1,
        attn_desc=AttnWindowDesc(num_chunks_in_sw=[-1], world_size=1),
        group_layout_descs={0: LAYOUT},
        shard_replication_desc=DEFAULT_SHARD_REPLICATION_DESC,
    )
    ctx.layout_desc_registry.get_registration.return_value = registration
    ctx.layout_desc_registry.require_registration.return_value = registration
    ctx.session_manager = SessionManager(token_hasher, ttl=600.0, cleanup_interval=None)
    ctx.storage_manager.submit_prefetch_task.return_value = PrefetchHandle(
        prefetch_request_id=7,
        external_request_id=REQUEST_ID,
        total_requested_keys=NUM_CHUNKS,
        submit_time=0.0,
    )
    return LookupModule(ctx), ctx


def _key(start_chunks: int = 0, request_configs=None) -> IPCCacheServerKey:
    num_tokens = NUM_CHUNKS * CHUNK_SIZE
    return IPCCacheServerKey.from_token_ids(
        model_name="m",
        world_size=1,
        worker_id=None,
        token_ids=tuple(range(num_tokens)),
        start=start_chunks * CHUNK_SIZE,
        end=num_tokens,
        request_id=REQUEST_ID,
        request_configs=request_configs,
    )


def _submitted_spec(ctx: MagicMock, call: int):
    return ctx.storage_manager.submit_prefetch_task.call_args_list[call].args[0]


def _apc_covered_lookup_hits_its_two_chunks(
    module: LookupModule, ctx: MagicMock, owners: tuple[int, int] = (0, 0)
):
    """The APC-covered lookup [2, 4) hits and locks chunks 2 and 3, in the
    L1 managers ``owners``."""
    module.lookup(_key(start_chunks=2), 1)
    first = _submitted_spec(ctx, 0)
    assert first.held_bytes == {}  # nothing locked before the first lookup
    locked = first.key_groups[0].keys
    assert len(locked) == 2
    ctx.storage_manager.query_prefetch_status.return_value = PrefetchResult(
        hit_cells=[Bitmap(2, 2)],
        l1_hit_cells=[Bitmap(2, 2)],
        l2_hit_cells=[Bitmap(2)],
        l1_owners=dict(zip(locked, owners, strict=True)),
    )
    status = module.query_prefetch_status(REQUEST_ID)
    assert status.restorable_hit_tokens == NUM_CHUNKS * CHUNK_SIZE
    return locked


@pytest.mark.parametrize(
    "owners, held_bytes",
    [
        ((0, 0), {0: 2 * OBJECT_BYTES}),
        ((0, 1), {0: OBJECT_BYTES, 1: OBJECT_BYTES}),
    ],
    ids=["one-l1", "two-l1s"],
)
def test_relookup_passes_the_earlier_lookups_locked_bytes_as_held(
    owners: tuple[int, int], held_bytes: dict[int, int]
) -> None:
    """The full re-lookup [0, 4) after the shrink reports the two objects the
    abandoned lookup still holds, per L1 holding them, so admission does not
    wait for them."""
    module, ctx = _module()
    locked = _apc_covered_lookup_hits_its_two_chunks(module, ctx, owners)

    module.lookup(_key(request_configs=HOLDS_PREVIOUS), 1)

    second = _submitted_spec(ctx, 1)
    assert [len(row.keys) for row in second.key_groups] == [NUM_CHUNKS]
    assert set(locked) <= set(second.key_groups[0].keys)
    assert second.held_bytes == held_bytes
    # The same objects, each with its L1 and size.
    assert dict(second.held_objects) == {
        key: (owner, OBJECT_BYTES) for (key, owner) in zip(locked, owners, strict=True)
    }


def test_lookup_without_the_hint_holds_nothing() -> None:
    """Without the connector's hint the earlier locks may be gone (freed, or
    expired), so the lookup claims no held bytes."""
    module, ctx = _module()
    _apc_covered_lookup_hits_its_two_chunks(module, ctx)

    module.lookup(_key(), 1)

    assert _submitted_spec(ctx, 1).held_bytes == {}


def test_relookup_that_holds_locks_is_admitted_ahead_of_new_lookups() -> None:
    """A NORMAL request queued ahead of the re-lookup would wait for the
    locks the re-lookup is holding, and the controller would stop at it
    without ever checking the re-lookup's held bytes. The re-lookup is a later
    leg of an admitted lookup, so it goes in at HIGH priority."""
    module, ctx = _module()
    _apc_covered_lookup_hits_its_two_chunks(module, ctx)

    module.lookup(_key(request_configs=HOLDS_PREVIOUS), 1)

    assert _submitted_spec(ctx, 0).priority == PrefetchPriority.NORMAL
    assert _submitted_spec(ctx, 1).priority == PrefetchPriority.HIGH


def test_lookup_that_holds_nothing_keeps_normal_priority() -> None:
    """Without held locks there is nothing to wait for, so a hinted lookup
    queues like any other."""
    module, ctx = _module()

    module.lookup(_key(request_configs=HOLDS_PREVIOUS), 1)

    assert _submitted_spec(ctx, 0).held_bytes == {}
    assert _submitted_spec(ctx, 0).priority == PrefetchPriority.NORMAL
