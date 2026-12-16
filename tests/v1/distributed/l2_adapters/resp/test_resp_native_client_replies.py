# SPDX-License-Identifier: Apache-2.0
"""Reply handling of the native RESP client against a scripted RESP2 server.

A reply the client does not expect must not leave bytes on the socket: the
next command on that connection would read them as its own reply and could
report another key's hit.
"""

# Standard
from collections.abc import Iterator
import queue
import select
import socket
import subprocess
import sys
import threading
import time

# Third Party
import pytest

lmcache_redis = pytest.importorskip("lmcache.lmcache_redis")


class _FakeRedis:
    """RESP2 server for GET/SET/EXISTS that returns scripted raw replies.

    ``overrides`` maps ``(command, key)`` to the raw bytes sent instead of
    the normal reply; ``b""`` leaves the command unanswered. ``commands``
    receives the name of every command as it arrives.
    """

    def __init__(self, overrides: dict[tuple[bytes, bytes], bytes]) -> None:
        self._overrides = overrides
        self._data: dict[bytes, bytes] = {}
        self._lock = threading.Lock()
        self.commands: queue.SimpleQueue[bytes] = queue.SimpleQueue()
        self._server = socket.create_server(("127.0.0.1", 0))
        self.port = self._server.getsockname()[1]
        self._stopping = threading.Event()
        self._conns_lock = threading.Lock()
        self._conns: list[socket.socket] = []
        self._serve_threads: list[threading.Thread] = []
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()

    def close(self) -> None:
        """Stop the server and join its threads.

        Closing the listening socket does not wake an ``accept()`` blocked in
        another thread on Linux, so a throwaway connection does, and the
        accepted connections are shut down so their readers return.
        """
        self._stopping.set()
        try:
            socket.create_connection(("127.0.0.1", self.port), timeout=1).close()
        except OSError:
            pass
        self._accept_thread.join(timeout=5)
        self._server.close()
        with self._conns_lock:
            conns, threads = list(self._conns), list(self._serve_threads)
        for conn in conns:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        for thread in threads:
            thread.join(timeout=5)
        leaked = [t.name for t in (self._accept_thread, *threads) if t.is_alive()]
        assert not leaked, f"fake server threads still running: {leaked}"

    def _accept_loop(self) -> None:
        while not self._stopping.is_set():
            try:
                conn, _ = self._server.accept()
            except OSError:
                return
            if self._stopping.is_set():
                conn.close()
                return
            thread = threading.Thread(target=self._serve, args=(conn,), daemon=True)
            with self._conns_lock:
                self._conns.append(conn)
                self._serve_threads.append(thread)
            thread.start()

    def _serve(self, conn: socket.socket) -> None:
        with conn, conn.makefile("rb") as stream:
            while True:
                header = stream.readline()
                if not header:
                    return
                args = []
                for _ in range(int(header[1:])):
                    length = int(stream.readline()[1:])
                    args.append(stream.read(length + 2)[:-2])
                self.commands.put(args[0])
                conn.sendall(self._reply(args))

    def _reply(self, args: list[bytes]) -> bytes:
        cmd, key = args[0], args[1]
        if (cmd, key) in self._overrides:
            return self._overrides[(cmd, key)]
        with self._lock:
            if cmd == b"SET":
                self._data[key] = args[2]
                return b"+OK\r\n"
            if cmd == b"EXISTS":
                return b":1\r\n" if key in self._data else b":0\r\n"
            if cmd == b"GET":
                value = self._data.get(key)
                if value is None:
                    return b"$-1\r\n"
                return b"$%d\r\n%s\r\n" % (len(value), value)
        raise AssertionError(f"unexpected command {args!r}")


def _run(client, future_id: int, timeout: float = 5.0) -> tuple:
    """Wait for ``future_id`` and return its ``(ok, error, per_key)``."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for fid, ok, err, per_key in client.drain_completions():
            if fid == future_id:
                return ok, err, per_key
        select.select([client.event_fd()], [], [], 0.05)
    raise AssertionError(f"timed out waiting for future {future_id}")


@pytest.fixture
def make_client() -> Iterator:
    """Start a fake server with the given overrides and a one-worker client.

    One worker runs each batch as a single tile on a single connection.
    """
    resources = []

    def _make(overrides: dict[tuple[bytes, bytes], bytes]):
        server = _FakeRedis(overrides)
        client = lmcache_redis.LMCacheRedisClient("127.0.0.1", server.port, 1)
        resources.append((server, client))
        return client

    yield _make
    for server, client in resources:
        client.close()
        server.close()


@pytest.mark.parametrize(
    "bad_reply",
    [b"-ERR x\r\n", b"$3\r\nabc\r\n"],
    ids=["error-line", "multi-line"],
)
def test_unexpected_exists_reply_fails_only_its_key(make_client, bad_reply) -> None:
    client = make_client({(b"EXISTS", b"bad"): bad_reply})
    payload = memoryview(bytearray(b"v" * 16))
    assert _run(client, client.submit_batch_set(["hit"], [payload]))[0]

    ok, err, per_key = _run(client, client.submit_batch_exists(["bad", "hit", "miss"]))

    assert ok, err
    assert per_key == [False, True, False]
    assert _run(client, client.submit_batch_exists(["hit"]))[2] == [True]


def test_set_error_reply_keeps_later_tiles_in_sync(make_client) -> None:
    client = make_client(
        {(b"SET", b"full"): b"-OOM command not allowed when used memory\r\n"}
    )
    payload = memoryview(bytearray(b"v" * 16))

    ok, err, _ = _run(client, client.submit_batch_set(["full"], [payload]))

    assert not ok
    assert "OOM" in err
    assert _run(client, client.submit_batch_set(["hit"], [payload]))[0]
    assert _run(client, client.submit_batch_exists(["hit", "miss"]))[2] == [
        True,
        False,
    ]


def test_get_of_missing_or_wrong_type_key_loads_the_rest(make_client) -> None:
    client = make_client({(b"GET", b"bad"): b"-WRONGTYPE Operation against a key\r\n"})
    # A 4 KiB value gives a size header ($4096) longer than a miss ($-1).
    stored = bytearray(b"kv-chunk" * 512)
    assert _run(client, client.submit_batch_set(["hit"], [memoryview(stored)]))[0]
    dst = [bytearray(len(stored)) for _ in range(3)]

    ok, err, per_key = _run(
        client,
        client.submit_batch_get(["miss", "bad", "hit"], [memoryview(d) for d in dst]),
    )

    assert ok, err
    assert per_key == [False, False, True]
    assert dst[2] == stored


# close() holds the GIL, so a close() that never returns would freeze pytest
# itself; the client runs in a child process that the test can kill.
_CLOSE_DURING_AUTH = """
import sys
from lmcache.lmcache_redis import LMCacheRedisClient

client = LMCacheRedisClient("127.0.0.1", int(sys.argv[1]), 1, "", "pw")
sys.stdin.readline()
client.close()
"""


def test_close_interrupts_a_stalled_auth() -> None:
    server = _FakeRedis({(b"AUTH", b"pw"): b""})
    proc = subprocess.Popen(
        [sys.executable, "-c", _CLOSE_DURING_AUTH, str(server.port)],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        assert server.commands.get(timeout=60) == b"AUTH"
        proc.stdin.write(b"\n")
        proc.stdin.flush()
        assert proc.wait(timeout=10) == 0
    except subprocess.TimeoutExpired:
        pytest.fail("close() did not interrupt the worker blocked in AUTH")
    finally:
        proc.kill()
        proc.wait()
        server.close()


_CLOSE_DURING_CONNECT = """
import sys
import time
from lmcache.lmcache_redis import LMCacheRedisClient

client = LMCacheRedisClient("127.0.0.1", int(sys.argv[1]), 1)
time.sleep(1)  # the worker is inside connect() by now
print("ready", flush=True)
sys.stdin.readline()
client.close()
"""


def _unreachable_server() -> tuple[socket.socket, list[socket.socket]]:
    """A listener whose accept queue is full: it drops further SYNs, so a
    connect() to it stays in progress, like towards a dead host."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(0)
    held = []
    for _ in range(3):
        s = socket.socket()
        s.setblocking(False)
        s.connect_ex(listener.getsockname())
        held.append(s)
    return listener, held


def test_close_interrupts_a_connect_in_progress() -> None:
    listener, held = _unreachable_server()
    probe = socket.socket()
    probe.setblocking(False)
    probe.connect_ex(listener.getsockname())
    if select.select([], [probe], [], 0.5)[1]:
        pytest.skip("cannot make a connect hang on this host")
    held.append(probe)
    proc = subprocess.Popen(
        [sys.executable, "-c", _CLOSE_DURING_CONNECT, str(listener.getsockname()[1])],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    try:
        assert select.select([proc.stdout], [], [], 30)[0], "client did not start"
        assert proc.stdout.readline().strip() == b"ready"
        proc.stdin.write(b"\n")
        proc.stdin.flush()
        assert proc.wait(timeout=10) == 0
    except subprocess.TimeoutExpired:
        pytest.fail("close() did not interrupt the worker blocked in connect()")
    finally:
        proc.kill()
        proc.wait()
        for s in [*held, listener]:
            s.close()
