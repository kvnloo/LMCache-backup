# SPDX-License-Identifier: Apache-2.0
"""Tests of the transfer-lane scheduler, which needs no nixl runtime."""

# Standard
import threading

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.transfer_channel.impl.nixl_impl import TransferLanes


def test_transfer_lanes_fill_the_least_loaded_lane() -> None:
    """A transfer goes to the lane with the fewest bytes in flight, not the
    next lane in turn."""
    lanes = TransferLanes(2)
    try:
        assert [lanes.post(n, lambda: None)[0] for n in (100, 10, 10)] == [0, 1, 1]
    finally:
        lanes.shutdown()


def test_transfer_lanes_pick_the_lane_with_fewest_bytes_in_flight():
    lanes = TransferLanes(2)
    try:
        first, _ = lanes.post(100, lambda: None)
        second, _ = lanes.post(10, lambda: None)
        assert second != first
        lanes.finish(first, 100)
        assert lanes.post(5, lambda: None)[0] == first
    finally:
        lanes.shutdown()


def test_transfer_lanes_post_from_one_thread_per_lane():
    lanes = TransferLanes(2)
    try:
        names = {}
        for nbytes in (1, 1, 1, 1):
            lane, name = lanes.post(nbytes, lambda: threading.current_thread().name)
            names.setdefault(lane, set()).add(name)
        assert len(names) == 2
        assert all(len(v) == 1 for v in names.values())
        assert names[0] != names[1]
    finally:
        lanes.shutdown()


def test_transfer_lanes_do_not_count_a_failed_post():
    lanes = TransferLanes(2)

    def fail():
        raise RuntimeError("post failed")

    try:
        with pytest.raises(RuntimeError, match="post failed"):
            lanes.post(100, fail)
        first, _ = lanes.post(1, lambda: None)
        assert lanes.post(1, lambda: None)[0] != first
    finally:
        lanes.shutdown()
