# SPDX-License-Identifier: Apache-2.0
"""Reply handling of the native RESP client against a scripted RESP2 server.

A reply the client does not expect must not leave bytes on the socket: the
next command on that connection would read them as its own reply and could
report another key's hit.
"""

# Standard
from collections.abc import Iterator
import os
import queue
import select
import shutil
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

    def __init__(
        self,
        overrides: dict[tuple[bytes, bytes], bytes],
        port: int = 0,
        drip_s: float = 0.0,
    ) -> None:
        self._overrides = overrides
        self._drip_s = drip_s  # pause between the bytes of every reply
        self._data: dict[bytes, bytes] = {}
        self._lock = threading.Lock()
        self.commands: queue.SimpleQueue[bytes] = queue.SimpleQueue()
        self._server = socket.create_server(("127.0.0.1", port))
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
                reply = self._reply(args)
                if not self._drip_s:
                    conn.sendall(reply)
                    continue
                for i in range(len(reply)):
                    conn.sendall(reply[i : i + 1])
                    time.sleep(self._drip_s)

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


def test_unreachable_server_fails_the_rest_of_a_tile_fast() -> None:
    """After the server vanishes and its port stops answering SYNs, a tile of
    five keys fails within about one connect deadline: the first reconnect
    gives up after 400 ms and the other keys do not try again."""
    server = _FakeRedis({})
    port = server.port
    client = lmcache_redis.LMCacheRedisClient(
        "127.0.0.1", port, 1, connect_timeout_ms=400
    )
    resources: list[socket.socket] = []
    try:
        payload = memoryview(bytearray(b"v" * 16))
        assert _run(client, client.submit_batch_set(["k"], [payload]))[0]
        server.close()
        # The port now answers nothing: its accept queue is full.
        listener = socket.create_server(("127.0.0.1", port), backlog=0)
        resources.append(listener)
        for _ in range(3):
            filler = socket.socket()
            filler.setblocking(False)
            filler.connect_ex(("127.0.0.1", port))
            resources.append(filler)

        start = time.monotonic()
        ok, err, per_key = _run(
            client,
            client.submit_batch_exists([f"k{i}" for i in range(5)]),
            timeout=15,
        )
        elapsed = time.monotonic() - start

        assert per_key == [False] * 5, (ok, err, per_key)
        assert elapsed < 1.2, f"tile took {elapsed:.2f} s"
    finally:
        client.close()
        for s in resources:
            s.close()


def _commands(server: _FakeRedis) -> list[bytes]:
    """The command names the server has received so far."""
    seen = []
    while True:
        try:
            seen.append(server.commands.get_nowait())
        except queue.Empty:
            return seen


def test_worker_survives_a_failed_first_connection() -> None:
    """A worker that cannot connect at start keeps running and connects on
    its first command once the server is there."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    client = lmcache_redis.LMCacheRedisClient(
        "127.0.0.1", port, 1, connect_timeout_ms=400
    )
    server = None
    try:
        time.sleep(0.3)  # the worker's first connection is refused by now
        server = _FakeRedis({}, port=port)
        time.sleep(1.3)  # past the reconnect backoff
        payload = memoryview(bytearray(b"v" * 16))
        assert _run(client, client.submit_batch_set(["k"], [payload]))[0]
        assert _run(client, client.submit_batch_exists(["k"]))[2] == [True]
    finally:
        client.close()
        if server is not None:
            server.close()


def test_a_stalled_auth_is_bounded_and_not_retried_per_key() -> None:
    server = _FakeRedis({(b"AUTH", b"pw"): b""})
    client = lmcache_redis.LMCacheRedisClient(
        "127.0.0.1", server.port, 1, "", "pw", 400
    )
    try:
        start = time.monotonic()
        ok, err, per_key = _run(
            client, client.submit_batch_exists(["a", "b", "c"]), timeout=5
        )
        elapsed = time.monotonic() - start
        assert per_key == [False] * 3, (ok, err, per_key)
        assert elapsed < 1.5, f"tile took {elapsed:.2f} s"
        assert _commands(server) == [b"AUTH"]
    finally:
        client.close()
        server.close()


def test_a_reply_trickling_in_does_not_outlast_the_deadline() -> None:
    """Each byte of the AUTH reply arrives within the socket timeout, but the
    whole reply takes 1.5 s against a 500 ms deadline: the deadline is checked
    on every read, not only handed to the socket once."""
    server = _FakeRedis({(b"AUTH", b"pw"): b"+OK\r\n"}, drip_s=0.3)
    client = lmcache_redis.LMCacheRedisClient(
        "127.0.0.1", server.port, 1, "", "pw", 500
    )
    try:
        start = time.monotonic()
        ok, err, per_key = _run(client, client.submit_batch_exists(["a"]), timeout=8)
        elapsed = time.monotonic() - start
        assert per_key == [False], (ok, err, per_key)
        assert elapsed < 1.2, f"tile took {elapsed:.2f} s"
        assert _commands(server) == [b"AUTH"]  # the EXISTS never went out
    finally:
        client.close()
        server.close()


def test_a_rejected_auth_is_not_retried_for_every_key() -> None:
    server = _FakeRedis({(b"AUTH", b"pw"): b"-ERR invalid password\r\n"})
    client = lmcache_redis.LMCacheRedisClient(
        "127.0.0.1", server.port, 1, "", "pw", 400
    )
    try:
        ok, err, per_key = _run(
            client, client.submit_batch_exists([f"k{i}" for i in range(5)])
        )
        assert per_key == [False] * 5, (ok, err, per_key)
        assert _commands(server) == [b"AUTH"]  # one attempt, not one per key
    finally:
        client.close()
        server.close()


# getaddrinfo() that takes two seconds for a host name, as in a DNS outage.
_SLOW_RESOLVER = """
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <netdb.h>
#include <stdlib.h>
#include <unistd.h>
int getaddrinfo(const char *n, const char *s, const struct addrinfo *h,
                struct addrinfo **r) {
  static int (*real)(const char *, const char *, const struct addrinfo *,
                     struct addrinfo **);
  if (!real) real = dlsym(RTLD_NEXT, "getaddrinfo");
  if (!(h && (h->ai_flags & AI_NUMERICHOST))) {
    const char *log = getenv("DNS_LOG");  // one byte per slow lookup
    if (log) {
      int fd = open(log, O_WRONLY | O_APPEND | O_CREAT, 0600);
      if (fd >= 0) { write(fd, "x", 1); close(fd); }
    }
    const char *secs = getenv("DNS_SLEEP");
    usleep((useconds_t)((secs ? atof(secs) : 2.0) * 1e6));
  }
  return real(n, s, h, r);
}
"""

_EXISTS_BY_NAME = """
import select, sys, time
from lmcache.lmcache_redis import LMCacheRedisClient

client = LMCacheRedisClient("localhost", int(sys.argv[1]), 1, connect_timeout_ms=300)
start = time.monotonic()
fid = client.submit_batch_exists(["a", "b"])
while True:
    done = [c for c in client.drain_completions() if c[0] == fid]
    if done:
        break
    select.select([client.event_fd()], [], [], 0.05)
print(f"{time.monotonic() - start:.2f}", flush=True)
client.close()
"""


@pytest.mark.skipif(sys.platform != "linux", reason="needs LD_PRELOAD")
def test_name_resolution_is_part_of_the_connect_deadline(tmp_path) -> None:
    """With a 2 s resolver and a 300 ms deadline, the worker gives up on the
    name after 300 ms instead of waiting for the resolver."""
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("no C compiler for the slow resolver")
    src = tmp_path / "slow_resolver.c"
    shim = tmp_path / "slow_resolver.so"
    src.write_text(_SLOW_RESOLVER)
    subprocess.run(
        [cc, "-shared", "-fPIC", "-o", str(shim), str(src), "-ldl"], check=True
    )
    env = {**os.environ, "LD_PRELOAD": str(shim)}
    try:
        out = subprocess.run(
            [sys.executable, "-c", _EXISTS_BY_NAME, "9"],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except subprocess.TimeoutExpired:
        pytest.fail("the request never completed: the worker waited for the resolver")
    assert out.returncode == 0, out.stderr
    assert float(out.stdout.strip().splitlines()[-1]) < 1.5, out.stdout


_MANY_WORKERS_BY_NAME = """
import sys, time
from lmcache.lmcache_redis import LMCacheRedisClient

client = LMCacheRedisClient("localhost", int(sys.argv[1]), 8, connect_timeout_ms=200)
time.sleep(0.7)
client.close()
"""


@pytest.mark.skipif(sys.platform != "linux", reason="needs LD_PRELOAD")
def test_workers_share_one_name_lookup(tmp_path) -> None:
    """Eight workers connect by name while the resolver is stuck: they wait
    on one lookup thread instead of starting eight."""
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("no C compiler for the slow resolver")
    src = tmp_path / "slow_resolver.c"
    shim = tmp_path / "slow_resolver.so"
    log = tmp_path / "lookups"
    src.write_text(_SLOW_RESOLVER)
    subprocess.run(
        [cc, "-shared", "-fPIC", "-o", str(shim), str(src), "-ldl"], check=True
    )
    env = {
        **os.environ,
        "LD_PRELOAD": str(shim),
        "DNS_LOG": str(log),
        "DNS_SLEEP": "30",  # still blocked when the child exits
    }
    out = subprocess.run(
        [sys.executable, "-c", _MANY_WORKERS_BY_NAME, "9"],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert out.returncode == 0, out.stderr
    assert log.stat().st_size == 1, log.stat().st_size


_HEALTHY_BY_NAME = """
import select, sys, time
from lmcache.lmcache_redis import LMCacheRedisClient


def run(client, fid):
    end = time.monotonic() + 8
    while time.monotonic() < end:
        for f, ok, err, per_key in client.drain_completions():
            if f == fid:
                return ok, err, per_key
        select.select([client.event_fd()], [], [], 0.05)
    raise SystemExit("timed out")


client = LMCacheRedisClient("localhost", int(sys.argv[1]), 8, connect_timeout_ms=2000)
keys = [f"k{i}" for i in range(32)]
payload = memoryview(bytearray(b"v" * 16))
ok, err, _ = run(client, client.submit_batch_set(keys, [payload] * 32))
ok2, err2, hits = run(client, client.submit_batch_exists(keys))
print(ok, ok2, sum(hits), flush=True)
client.close()
"""


@pytest.mark.skipif(sys.platform != "linux", reason="needs LD_PRELOAD")
def test_every_worker_connects_by_name_when_dns_is_slow_but_healthy(tmp_path) -> None:
    """A lookup takes 0.3 s against a 2 s deadline: all eight workers must end
    up connected, none turned away because others are resolving."""
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("no C compiler for the slow resolver")
    src = tmp_path / "slow_resolver.c"
    shim = tmp_path / "slow_resolver.so"
    src.write_text(_SLOW_RESOLVER)
    subprocess.run(
        [cc, "-shared", "-fPIC", "-o", str(shim), str(src), "-ldl"], check=True
    )
    server = _FakeRedis({})
    try:
        out = subprocess.run(
            [sys.executable, "-c", _HEALTHY_BY_NAME, str(server.port)],
            env={**os.environ, "LD_PRELOAD": str(shim), "DNS_SLEEP": "0.3"},
            capture_output=True,
            text=True,
            timeout=20,
        )
    finally:
        server.close()
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ["True", "True", "32"], (out.stdout, out.stderr)
