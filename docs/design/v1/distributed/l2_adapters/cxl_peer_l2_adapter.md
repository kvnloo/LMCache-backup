# CXL Borrowing Peer Adapter (experimental)

`lmcache/v1/distributed/l2_adapters/cxl_peer_l2_adapter.py`

When two hosts map the same CXL pool, a peer's KV is already addressable
here. The adapter (`cxl_peer`) borrows it in place: the owner keeps its read
lock, and this host copies from its own mapping of the owner's slab into GPU
memory. Nothing is copied between hosts and no local L1 capacity is used.

```text
        shared CXL pool (one Device-DAX device, mapped by both hosts)
 ┌─────────── owner's slab ───────────┐ ┌──────── borrower's slab ────────┐
 └────────────▲───────────────────────┘ └─────────────────────────────────┘
              │ view (no copy)
 borrower: CXL shadow L1 ── BorrowedMemoryObj(view) ──► GPU DMA ──► GPU
 owner:    read lock held until the borrower's last reader finished
```

| Step | What happens |
|---|---|
| lookup | the owner read-locks the chunk and answers its offset in the slab |
| load | the shadow L1's placeholder is bound to a view of the mapped slab, with the lock as its lease |
| retrieve | `(CXL, SHADOW)` selects GPU DMA, which copies from the view |
| last reader done | the shadow L1 frees the view, which unlocks the owner's chunk |

Leases and unlock batching are `BorrowingPeerL2AdapterBase`'s, shared with
the [GDR adapter](gdr_peer_l2_adapter.md). This class maps the slab, with the
existing `SharedDevDaxRegion`, binds the views, and decides when the slab can
be unpinned.

## When a view stops being valid

- **Near the owner's read TTL**: `is_valid()` turns False 5 s
  (`READ_WINDOW_S`) before the lock may lapse, so a copy already queued has
  that long to finish.
- **Close**: the first attempt ends every lease for new reads. It is refused
  while objects are still borrowed, until `READ_WINDOW_S` later, so a copy
  already queued finishes before the slab is unpinned. A retry after that
  drops the views still left; only a reader that holds a tensor can refuse
  it. A closing storage manager closes its shadow L1s first, which ends every
  lease.
- **Owner restart**: the owner registers a new `session_id` and its peers
  close the adapter, which ends the old leases. Until then a retrieve can copy
  bytes the new owner already overwrote; nothing in the pool itself marks the
  restart. Peer RPCs do not carry the session either. If the owner comes back
  on the same port, which needs a pinned `--p2p-rpc-port`, an unlock for an
  old borrow can release another reader's lock there, and a slab that moved
  is read at the wrong offset.

An older reader may still hold a view that can no longer be read. A new
request for the key then puts its fresh view in the shadow L1 instead, with
the older reader's lock. The old view is released with the fresh one, since a
copy from it may still be queued.

## Discovery

`--p2p-load-mode cxl` turns it on. The server adds a CXL shadow L1 and
registers its `DevDaxSlab` (pool, range, read TTL, a session id per process)
as coordinator metadata. The P2P controller, otherwise the same as for `l1`,
serves `(CXL, LOCAL)` instead of the DRAM L1, starts no transfer channel, and
connects each server of the same pool.

- **Overlapping slabs**: their servers overwrite each other's KV, so nobody
  borrows from any of them, and one already connected is removed at the same
  poll. A crashed owner that restarts under a new instance id looks the same
  until the coordinator drops its old registration (30 s by default); it is
  borrowed from again after that.
- **Refused removal**: the adapter no longer serves lookups, so the peer is
  not reported as connected. Every poll retries the removal, and a peer that
  is listed reconnects once it succeeds.
