# SPDX-License-Identifier: Apache-2.0
"""Tests for the cache event log subscriber: line encoding, file output, and
the observability CLI that configures it."""

# Standard
import argparse
import json
import time

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import L1BackendType, ObjectKey
from lmcache.v1.distributed.internal_api import L1ObjectMeta
from lmcache.v1.mp_observability.config import (
    add_observability_args,
    parse_args_to_observability_config,
)
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import EventBus, EventBusConfig
from lmcache.v1.mp_observability.subscribers.logging.cache_event_log import (
    DEFAULT_CACHE_EVENT_LOG_EVENTS,
    CacheEventLogConfig,
    CacheEventLogSubscriber,
    encode_event,
    encode_object_key,
)


def make_key(chunk_id: int, kv_rank: int = 0, salt: str = "") -> ObjectKey:
    return ObjectKey(
        chunk_hash=chunk_id.to_bytes(4, byteorder="big"),
        model_name="llama",
        kv_rank=kv_rank,
        cache_salt=salt,
    )


class TestEncoding:
    def test_object_key(self):
        assert encode_object_key(make_key(1, kv_rank=3)) == "0x00000001/3/0"

    def test_object_key_with_salt(self):
        assert encode_object_key(make_key(1, salt="u7")) == "0x00000001/0/0/u7"

    def test_line_carries_time_type_request_and_data(self):
        line = encode_event(
            Event(
                event_type=EventType.L2_KEYS_STORED,
                timestamp=12.5,
                session_id="cmpl-abc-0",
                metadata={"keys": [make_key(1), make_key(2)], "backend": "fs"},
            )
        )

        assert line.endswith("\n")
        assert json.loads(line) == {
            "ts": 12.5,
            "ev": "l2.keys.stored",
            "req": "cmpl-abc-0",
            "data": {"keys": ["0x00000001/0/0", "0x00000002/0/0"], "backend": "fs"},
        }

    def test_lookup_token_ids_are_left_out(self):
        line = encode_event(
            Event(
                event_type=EventType.MP_LOOKUP,
                session_id="cmpl-abc-0",
                metadata={"chunk_hashes": [b"\x0a"], "token_ids": [1, 2, 3]},
            )
        )
        assert json.loads(line)["data"] == {"chunk_hashes": ["0x0a"]}

    def test_request_is_omitted_when_unset(self):
        line = encode_event(Event(event_type=EventType.L2_KEYS_EVICTED))
        assert "req" not in json.loads(line)

    def test_nested_metadata(self):
        line = encode_event(
            Event(
                event_type=EventType.L1_KEYS_EVICTED,
                metadata={
                    "keys": [make_key(1)],
                    "meta": [L1ObjectMeta(size_bytes=4096, backend=L1BackendType.DRAM)],
                    "chunk_hashes": [b"\x0a"],
                    "per_salt": {"": 1},
                },
            )
        )
        assert json.loads(line)["data"] == {
            "keys": ["0x00000001/0/0"],
            "meta": [{"size_bytes": 4096, "backend": L1BackendType.DRAM.value}],
            "chunk_hashes": ["0x0a"],
            "per_salt": {"": 1},
        }


class TestSubscriber:
    def test_requires_a_path(self):
        with pytest.raises(ValueError):
            CacheEventLogSubscriber(CacheEventLogConfig())

    def test_writes_only_the_configured_events(self, tmp_path):
        path = tmp_path / "logs" / "cache_events.jsonl"
        bus = EventBus(EventBusConfig(enabled=True))
        bus.register_subscriber(
            CacheEventLogSubscriber(
                CacheEventLogConfig(path=str(path), events=(EventType.L2_KEYS_STORED,))
            )
        )
        bus.start()
        bus.publish(
            Event(
                event_type=EventType.L2_KEYS_STORED,
                metadata={"keys": [make_key(1)], "sizes": [4096], "backend": "fs"},
            )
        )
        bus.publish(Event(event_type=EventType.L2_KEYS_EVICTED))
        time.sleep(0.2)
        bus.stop()

        lines = [json.loads(line) for line in path.read_text().splitlines()]
        assert [line["ev"] for line in lines] == ["l2.keys.stored"]
        assert lines[0]["data"]["backend"] == "fs"

    def test_appends_across_restarts(self, tmp_path):
        path = tmp_path / "cache_events.jsonl"
        for _ in range(2):
            bus = EventBus(EventBusConfig(enabled=True))
            bus.register_subscriber(
                CacheEventLogSubscriber(CacheEventLogConfig(path=str(path)))
            )
            bus.start()
            bus.publish(Event(event_type=EventType.L2_KEYS_EVICTED))
            time.sleep(0.2)
            bus.stop()

        assert len(path.read_text().splitlines()) == 2

    def test_events_the_bus_drops_leave_a_marker(self, tmp_path):
        path = tmp_path / "cache_events.jsonl"
        bus = EventBus(EventBusConfig(enabled=True, max_queue_size=1))
        bus.register_subscriber(
            CacheEventLogSubscriber(CacheEventLogConfig(path=str(path)))
        )
        # Not started: the first event fills the queue, the next two drop.
        for _ in range(3):
            bus.publish(Event(event_type=EventType.L2_KEYS_EVICTED))
        bus.stop()

        lines = [json.loads(line) for line in path.read_text().splitlines()]
        assert [line["ev"] for line in lines] == [
            "event_bus.dropped",
            "l2.keys.evicted",
        ]
        assert lines[0]["data"] == {"dropped": 2, "total": 2}


class TestCli:
    @staticmethod
    def parse(argv: list[str]):
        parser = add_observability_args(argparse.ArgumentParser())
        return parse_args_to_observability_config(parser.parse_args(argv))

    def test_disabled_by_default(self):
        config = self.parse([])
        assert not config.cache_event_log.enabled
        assert config.cache_event_log.events == DEFAULT_CACHE_EVENT_LOG_EVENTS

    def test_path_and_events(self):
        config = self.parse(
            [
                "--cache-event-log-path=/tmp/x.jsonl",
                "--cache-event-log-events=l2.keys.stored, l1.keys.evicted",
            ]
        )
        assert config.cache_event_log == CacheEventLogConfig(
            path="/tmp/x.jsonl",
            events=(EventType.L2_KEYS_STORED, EventType.L1_KEYS_EVICTED),
        )

    def test_rejects_unknown_event(self):
        with pytest.raises(ValueError, match="l2.keys.nope"):
            self.parse(["--cache-event-log-events=l2.keys.nope"])

    def test_requires_the_event_bus(self):
        with pytest.raises(ValueError, match="cache-event-log-path"):
            self.parse(
                ["--cache-event-log-path=/tmp/x.jsonl", "--disable-observability"]
            )
