# SPDX-License-Identifier: Apache-2.0

"""Cache event log subscriber.

Writes key-level cache events (lookups, stores, L1 and L2 puts, hits and
removals) to a JSONL file for offline analysis of cache behaviour, such as
chunk lifetimes, reuse and L2 write volume. File I/O runs on the EventBus
drain thread, off the request path.
"""

# Future
from __future__ import annotations

# Standard
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
import enum
import io
import json
import time

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import (
    EventBus,
    EventCallback,
    EventSubscriber,
)

logger = init_logger(__name__)

DEFAULT_CACHE_EVENT_LOG_EVENTS: tuple[EventType, ...] = (
    EventType.MP_LOOKUP,
    EventType.MP_LOOKUP_PREFETCH_END,
    EventType.MP_STORE_KEYS,
    EventType.L1_WRITE_FINISHED,
    EventType.L1_KEYS_ACCESSED,
    EventType.L1_KEYS_EVICTED,
    EventType.L2_KEYS_STORED,
    EventType.L2_KEYS_ACCESSED,
    EventType.L2_KEYS_DELETED,
    EventType.L2_KEYS_EVICTED,
)
"""Lookups (request -> chunk hashes), stores (request -> keys), L1 and L2
puts, hits and removals."""

_FLUSH_INTERVAL_S = 1.0

_OMITTED_METADATA = frozenset({"token_ids"})
"""Metadata left out of the log: a lookup's token ids are large, and the
chunk hashes already identify the prefix."""

DROPPED_MARKER = "event_bus.dropped"
"""``ev`` of the line marking events the EventBus dropped (queue full)."""


@dataclass
class CacheEventLogConfig:
    """Configuration for the cache event log.

    Attributes:
        path: JSONL file to write. Empty disables the log.
        events: Event types to record.
    """

    path: str = ""
    events: tuple[EventType, ...] = field(
        default_factory=lambda: DEFAULT_CACHE_EVENT_LOG_EVENTS
    )

    @property
    def enabled(self) -> bool:
        """Whether the cache event log is enabled."""
        return bool(self.path)


def encode_object_key(key: ObjectKey) -> str:
    """Encode an ObjectKey as ``0x<chunk_hash>/<kv_rank>/<object_group_id>``,
    with ``/<cache_salt>`` appended when the salt is set.

    The leading ``0x<chunk_hash>`` matches the lookup hash log's encoding, so
    the two logs join on it.

    Args:
        key: The key to encode.

    Returns:
        The encoded key.
    """
    encoded = f"0x{key.chunk_hash.hex()}/{key.kv_rank}/{key.object_group_id}"
    return f"{encoded}/{key.cache_salt}" if key.cache_salt else encoded


def _to_json(value: object) -> object:
    """Convert event metadata into JSON-serializable values.

    ObjectKeys use :func:`encode_object_key`, bytes become ``0x``-prefixed hex,
    enums their value, dataclasses dicts; anything else unknown is
    stringified rather than dropped.
    """
    if isinstance(value, ObjectKey):
        return encode_object_key(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, bytes):
        return "0x" + value.hex()
    if isinstance(value, Mapping):
        return {str(_to_json(k)): _to_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_to_json(v) for v in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _to_json(getattr(value, f.name)) for f in fields(value)}
    return str(value)


def encode_event(event: Event) -> str:
    """Encode one event as a JSONL line.

    Line schema: ``{"ts": <publish time, s>, "ev": <EventType value>,
    "req": <session_id, omitted when empty>, "data": <metadata>}``. Token ids
    are left out of ``data``.

    Args:
        event: The event to encode.

    Returns:
        The JSON line, newline-terminated.
    """
    record: dict[str, object] = {"ts": event.timestamp, "ev": event.event_type.value}
    if event.session_id:
        record["req"] = event.session_id
    record["data"] = _to_json(
        {k: v for k, v in event.metadata.items() if k not in _OMITTED_METADATA}
    )
    return json.dumps(record, separators=(",", ":")) + "\n"


class CacheEventLogSubscriber(EventSubscriber):
    """Writes the configured events to a JSONL file.

    The file is flushed by the first event at least a second after the last
    flush, and on shutdown; a crash loses what was written since the last
    flush. When the EventBus drops events (queue full), a
    ``{"ev": "event_bus.dropped", "data": {"dropped": n, "total": t}}`` line
    is written before the next logged event, so a gap in the log is visible;
    ``n`` counts every dropped event, logged types or not.

    Args:
        config: The log configuration; ``config.path`` must be set.

    Raises:
        ValueError: If ``config.path`` is empty.
    """

    def __init__(self, config: CacheEventLogConfig) -> None:
        if not config.enabled:
            raise ValueError("CacheEventLogSubscriber needs a path")
        self._events = config.events
        path = Path(config.path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle: io.TextIOWrapper | None = open(path, "a", encoding="utf-8")
        self._last_flush = time.monotonic()
        self._bus: EventBus | None = None
        self._dropped_seen = 0
        logger.info(
            "Cache event log: %s (%s)",
            path,
            ", ".join(e.value for e in self._events),
        )

    def get_subscriptions(self) -> dict[EventType, EventCallback]:
        return {event_type: self._on_event for event_type in self._events}

    def register(self, bus: EventBus) -> None:
        """Subscribe, and keep the bus to notice the events it drops."""
        self._bus = bus
        self._dropped_seen = bus.dropped_events_count()
        super().register(bus)

    def shutdown(self) -> None:
        """Flush and close the file."""
        if self._handle is not None:
            self._mark_dropped()
            self._handle.close()
            self._handle = None

    def _mark_dropped(self) -> None:
        assert self._handle is not None
        if self._bus is None:
            return
        total = self._bus.dropped_events_count()
        if total == self._dropped_seen:
            return
        record = {
            "ts": time.time(),
            "ev": DROPPED_MARKER,
            "data": {"dropped": total - self._dropped_seen, "total": total},
        }
        self._handle.write(json.dumps(record, separators=(",", ":")) + "\n")
        self._dropped_seen = total

    def _on_event(self, event: Event) -> None:
        if self._handle is None:
            return
        self._mark_dropped()
        self._handle.write(encode_event(event))
        now = time.monotonic()
        if now - self._last_flush >= _FLUSH_INTERVAL_S:
            self._handle.flush()
            self._last_flush = now
