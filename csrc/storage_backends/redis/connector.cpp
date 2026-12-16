// SPDX-License-Identifier: Apache-2.0

#include "connector.h"
#include <algorithm>
#include <fcntl.h>
#include <poll.h>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>

namespace lmcache {
namespace connector {

namespace {

constexpr size_t kMaxRespLineLength = 1024 * 1024;

// How often a connect in progress looks at the stop flag.
constexpr int kConnectPollMs = 50;

// After a failed connect, a connection does not try again for this long, so
// the rest of a tile fails at once instead of waiting out the connect
// deadline key after key.
constexpr int kReconnectBackoffMs = 1000;

// Error, status, integer and null replies end at their first CRLF; the other
// types (bulk strings, arrays) carry more data after it.
bool is_single_line_reply(const std::string& line) {
  switch (line[0]) {
    case '-':
    case '+':
    case ':':
      return true;
    default:
      return line == WorkerConn::null_bulk || line == "*-1\r\n";
  }
}

// `line` is the first line of a reply that is not the expected one. After a
// single-line reply the stream is in sync, so RedisReplyError lets the
// caller keep the connection; otherwise the rest of the reply is still
// unread and the caller must drop the connection.
[[noreturn]] void throw_unexpected_reply(std::string_view op,
                                         const std::string& line) {
  std::string msg = std::string(op) + ": unexpected reply: " +
                    line.substr(0, line.size() - WorkerConn::crlf_len);
  if (is_single_line_reply(line)) {
    throw RedisReplyError(msg);
  }
  throw std::runtime_error(msg);
}

// The state a name-resolution thread shares with the connections waiting for
// it. It owns the result, so a wait that gives up needs no cleanup: the result
// is freed with the last reference.
struct ResolveState {
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
  int err = 0;
  struct addrinfo* result = nullptr;
  ~ResolveState() {
    if (result) freeaddrinfo(result);
  }
};

// getaddrinfo() cannot be interrupted, so a thread whose waiters gave up keeps
// running until the resolver answers. Connections to the same name share the
// lookup that is in flight instead of starting their own: during a long DNS
// outage the retries of all workers add no threads, and when DNS is healthy
// no worker is turned away.
std::mutex g_resolving_mu;
std::map<std::string, std::shared_ptr<ResolveState>> g_resolving;

// Resolves `host` to IPv4 addresses without waiting longer than the deadline
// (when `has_deadline`) or after `stopping` turned true. An address literal
// is parsed on the spot; a name is resolved by a thread (see above).
std::shared_ptr<struct addrinfo> resolve_ipv4(
    const std::string& host, int port, bool has_deadline,
    std::chrono::steady_clock::time_point deadline,
    const std::function<bool()>& stopping) {
  const std::string port_str = std::to_string(port);
  struct addrinfo hints = {}, *result = nullptr;
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;

  // An address literal needs no lookup.
  hints.ai_flags = AI_NUMERICHOST | AI_NUMERICSERV;
  int err = getaddrinfo(host.c_str(), port_str.c_str(), &hints, &result);
  if (err == 0) {
    return std::shared_ptr<struct addrinfo>(result, freeaddrinfo);
  }
  if (err != EAI_NONAME) {
    throw std::runtime_error(std::string("getaddrinfo failed: ") +
                             gai_strerror(err));
  }

  const std::string key = host + ":" + port_str;
  std::shared_ptr<ResolveState> state;
  {
    std::lock_guard<std::mutex> lk(g_resolving_mu);
    auto it = g_resolving.find(key);
    if (it != g_resolving.end()) {
      state = it->second;  // join the lookup in flight
    } else {
      state = std::make_shared<ResolveState>();
      g_resolving[key] = state;
      try {
        std::thread([state, key, host, port_str]() {
          struct addrinfo h = {}, *res = nullptr;
          h.ai_family = AF_INET;
          h.ai_socktype = SOCK_STREAM;
          const int e = getaddrinfo(host.c_str(), port_str.c_str(), &h, &res);
          {
            std::lock_guard<std::mutex> lk(state->mu);
            state->err = e;
            state->result = res;
            state->done = true;
            state->cv.notify_all();
          }
          std::lock_guard<std::mutex> lk(g_resolving_mu);
          auto it = g_resolving.find(key);
          if (it != g_resolving.end() && it->second == state) {
            g_resolving.erase(it);
          }
        }).detach();
      } catch (...) {
        g_resolving.erase(key);  // no thread: the next attempt starts one
        throw;
      }
    }
  }

  std::unique_lock<std::mutex> lk(state->mu);
  while (!state->done) {
    if (stopping && stopping()) {
      throw std::runtime_error("connector is stopping");
    }
    auto wake =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
    if (has_deadline) {
      if (std::chrono::steady_clock::now() >= deadline) {
        throw std::runtime_error("name resolution timed out");
      }
      wake = std::min(wake, deadline);
    }
    state->cv.wait_until(lk, wake);
  }
  if (state->err != 0) {
    throw std::runtime_error(std::string("getaddrinfo failed: ") +
                             gai_strerror(state->err));
  }
  // The result lives as long as `state`, which the returned pointer keeps.
  return std::shared_ptr<struct addrinfo>(state->result,
                                          [state](struct addrinfo*) {});
}

}  // namespace

void WorkerConn::set_io_timeout(int timeout_ms) {
  struct timeval tv;
  tv.tv_sec = timeout_ms / 1000;
  tv.tv_usec = (timeout_ms % 1000) * 1000;
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

void WorkerConn::connect(const std::string& h, int p, int timeout_ms,
                         const std::function<bool()>& stopping) {
  host = h;
  port = p;

  // The deadline covers name resolution as well as the connect.
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);

  // 1. resolve host
  auto result = resolve_ipv4(h, p, timeout_ms > 0, deadline, stopping);

  // 2. create socket
  fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    throw std::runtime_error("failed to create socket");
  }

  // 3. connect to host. Not a blocking connect(): towards an unreachable
  // server it only returns when the kernel gives up (minutes), and close()
  // cannot reach a socket that is not tracked yet. Wait in short polls and
  // look at the stop flag in between instead.
  const int flags = fcntl(fd, F_GETFL, 0);
  if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
    close_socket();
    throw std::runtime_error("failed to set socket non-blocking");
  }
  int rc = ::connect(fd, result->ai_addr, result->ai_addrlen);
  if (rc < 0 && errno != EINPROGRESS) {
    close_socket();
    throw std::runtime_error("connection failed");
  }
  while (rc < 0) {
    if (stopping && stopping()) {
      close_socket();
      throw std::runtime_error("connector is stopping");
    }
    int wait_ms = kConnectPollMs;
    if (timeout_ms > 0) {
      const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                            deadline - std::chrono::steady_clock::now())
                            .count();
      if (left <= 0) {
        close_socket();
        throw std::runtime_error("connection timed out");
      }
      wait_ms = static_cast<int>(std::min<long long>(wait_ms, left));
    }
    struct pollfd pfd = {fd, POLLOUT, 0};
    const int n = ::poll(&pfd, 1, wait_ms);
    if (n < 0 && errno != EINTR) {
      close_socket();
      throw std::runtime_error("connection failed");
    }
    if (n > 0) {
      int so_error = 0;
      socklen_t len = sizeof(so_error);
      if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_error, &len) < 0 ||
          so_error != 0) {
        close_socket();
        throw std::runtime_error("connection failed");
      }
      break;
    }
  }
  if (fcntl(fd, F_SETFL, flags) < 0) {
    close_socket();
    throw std::runtime_error("failed to restore blocking socket");
  }
}

void WorkerConn::close_socket() {
  if (fd >= 0) {
    ::close(fd);
    fd = -1;
  }
  authed = false;
  has_io_deadline = false;
}

void WorkerConn::set_io_deadline(
    std::chrono::steady_clock::time_point deadline) {
  io_deadline = deadline;
  has_io_deadline = true;
}

void WorkerConn::clear_io_deadline() {
  has_io_deadline = false;
  set_io_timeout(0);  // later commands wait as long as they need
}

// SO_RCVTIMEO and SO_SNDTIMEO apply to each call, so a peer that sends one
// byte at a time could keep a read going for as long as it likes. Before
// each socket operation: fail when the deadline has passed, otherwise cut
// the socket timeout to the time left.
void WorkerConn::enforce_io_deadline() {
  if (!has_io_deadline) return;
  const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
                        io_deadline - std::chrono::steady_clock::now())
                        .count();
  if (left <= 0) {
    throw std::runtime_error("connection timed out");
  }
  set_io_timeout(static_cast<int>(left));
}

// call send multiple times until all the data is sent
void WorkerConn::send_all(const void* data, size_t len) {
  size_t sent_so_far = 0;
  const char* ptr = static_cast<const char*>(data);
  while (sent_so_far < len) {
    enforce_io_deadline();
    ssize_t n = ::send(fd, ptr + sent_so_far, len - sent_so_far, 0);
    if (n < 0) {
      if (errno == EINTR) {
        continue;  // retry on EINTR
      }
      throw std::runtime_error("socket send failed");
    }
    if (n == 0) {
      throw std::runtime_error("socket send failed: connection closed");
    }
    sent_so_far += n;
  }
}

// scatter gather send
void WorkerConn::send_multipart(
    const std::vector<std::pair<const void*, size_t>>& parts) {
  if (parts.empty()) return;

  std::vector<struct iovec> iov;
  iov.reserve(parts.size());
  for (const auto& part : parts) {
    iov.push_back({const_cast<void*>(part.first), part.second});
  }

  size_t total_to_send = 0;
  for (const auto& part : parts) {
    total_to_send += part.second;
  }

  size_t sent_so_far = 0;
  size_t iov_idx = 0;

  while (sent_so_far < total_to_send) {
    enforce_io_deadline();
    ssize_t n = ::writev(fd, &iov[iov_idx], iov.size() - iov_idx);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      throw std::runtime_error("socket writev failed");
    }
    if (n == 0) {
      throw std::runtime_error("socket writev failed: connection closed");
    }

    sent_so_far += n;

    // adjust iovec for partial writes
    size_t remaining = n;
    while (remaining > 0 && iov_idx < iov.size()) {
      if (remaining >= iov[iov_idx].iov_len) {
        remaining -= iov[iov_idx].iov_len;
        iov_idx++;
      } else {
        iov[iov_idx].iov_base =
            static_cast<char*>(iov[iov_idx].iov_base) + remaining;
        iov[iov_idx].iov_len -= remaining;
        remaining = 0;
      }
    }
  }
}

void WorkerConn::recv_exactly(void* buf, size_t len) {
  size_t recv_so_far = 0;
  char* ptr = static_cast<char*>(buf);
  while (recv_so_far < len) {
    enforce_io_deadline();
    ssize_t n = ::recv(fd, ptr + recv_so_far, len - recv_so_far, 0);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      throw std::runtime_error("socket recv failed");
    }
    if (n == 0) {
      throw std::runtime_error("socket recv failed: connection closed");
    }
    recv_so_far += n;
  }
}

std::string WorkerConn::recv_line(std::string_view prefix) {
  std::string line(prefix);
  line.reserve(128);
  size_t crlf_pos = line.find(crlf);
  if (crlf_pos != std::string::npos) {
    if (crlf_pos + crlf_len != line.size()) {
      // Bytes after the CRLF belong to no reply we asked for.
      throw std::runtime_error("RESP reply shorter than the bytes read");
    }
    return line;
  }
  for (;;) {
    if (line.size() >= kMaxRespLineLength) {
      throw std::runtime_error("RESP line exceeds maximum length");
    }

    char c;
    recv_exactly(&c, 1);
    line.push_back(c);
    size_t n = line.size();
    if (n >= 2 && line[n - 2] == '\r' && line[n - 1] == '\n') {
      return line;
    }
  }
}

void WorkerConn::authenticate_if_needed() {
  if (authed) return;
  if (password.empty()) return;

  if (!username.empty()) {
    // auth username password
    std::string u =
        "$" + std::to_string(username.size()) + "\r\n" + username + "\r\n";
    std::string p =
        "$" + std::to_string(password.size()) + "\r\n" + password + "\r\n";
    static constexpr std::string_view auth_prefix = "*3\r\n$4\r\nAUTH\r\n";

    send_multipart({
        {auth_prefix.data(), auth_prefix.size()},
        {u.data(), u.size()},
        {p.data(), p.size()},
    });
  } else {
    // auth password
    std::string p =
        "$" + std::to_string(password.size()) + "\r\n" + password + "\r\n";
    static constexpr std::string_view auth_prefix = "*2\r\n$4\r\nAUTH\r\n";

    send_multipart({
        {auth_prefix.data(), auth_prefix.size()},
        {p.data(), p.size()},
    });
  }

  std::string line = recv_line();
  if (line.rfind("+OK\r\n", 0) == 0) {
    authed = true;
    return;
  }
  if (!line.empty() && line[0] == '-') {
    throw std::runtime_error("AUTH failed: " + line);
  }
  throw std::runtime_error("AUTH failed: unexpected reply: " + line);
}

const std::string& WorkerConn::make_key_header(const std::string& key) {
  key_header_buf.clear();

  const size_t needed = key.size() + 16;
  if (needed > key_header_buf.capacity()) {
    key_header_buf.reserve(needed);
  }

  key_header_buf += '$';
  key_header_buf += std::to_string(key.size());
  key_header_buf += crlf;
  key_header_buf += key;
  key_header_buf += crlf;

  return key_header_buf;
}

const std::string& WorkerConn::make_size_header(size_t batch_chunk_num_bytes) {
  size_header_buf.clear();

  size_header_buf += '$';
  size_header_buf += std::to_string(batch_chunk_num_bytes);
  size_header_buf += crlf;

  return size_header_buf;
}

/*
GET, SET, EXISTS and DEL compare the reply with the bytes they expect, so
the common case costs a single recv. Any other reply is read up to its first
CRLF: if that completes the reply (an error line, for example), the command
throws RedisReplyError and the connection stays in sync. Otherwise
run_command() drops the connection, because the next command would read the
leftover bytes as its own reply.
*/

RedisConnector::RedisConnector(std::string host, int port, int num_workers,
                               std::string username, std::string password,
                               int connect_timeout_ms)
    : ConnectorBase(num_workers),
      host_(std::move(host)),
      port_(port),
      connect_timeout_ms_(connect_timeout_ms),
      username_(std::move(username)),
      password_(std::move(password)) {
  worker_fds_.reserve(num_workers);
  start_workers();  // start after derived class is fully constructed
}

RedisConnector::~RedisConnector() { close(); }

WorkerConn RedisConnector::create_connection() {
  WorkerConn conn;
  conn.username = username_;
  conn.password = password_;
  try {
    open_connection(conn);
  } catch (const std::exception& e) {
    // A worker that fails to connect at start must not end: its queued
    // requests would never complete, even after the server is back. It
    // connects on its first command, like after any other lost connection.
    if (is_stopping()) {
      throw;
    }
    fprintf(stderr, "[LMCache Redis] initial connection failed: %s\n",
            e.what());
  }
  return conn;
}

void RedisConnector::open_connection(WorkerConn& conn) {
  if (is_stopping()) {
    throw std::runtime_error("connector is stopping");
  }
  if (std::chrono::steady_clock::now() < conn.retry_after) {
    throw std::runtime_error("reconnect backed off after a failed attempt");
  }
  // One deadline for resolving, connecting and authenticating. Any failure
  // of the three backs the connection off: a server that accepts but never
  // answers AUTH, or rejects the credentials, must not be retried for every
  // remaining key either.
  const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(connect_timeout_ms_);
  try {
    conn.connect(host_, port_, connect_timeout_ms_,
                 [this] { return is_stopping(); });

    // Track the socket before AUTH so that close() can interrupt a server
    // that accepts the connection but never answers.
    {
      std::lock_guard<std::mutex> lk(worker_fds_mu_);
      // close() sets the stop flag before shutdown_connections() takes this
      // lock, so a socket that misses the shutdown pass is closed here
      // instead.
      if (is_stopping()) {
        conn.close_socket();
        throw std::runtime_error("connector is stopping");
      }
      worker_fds_.push_back(conn.fd);
    }
    if (connect_timeout_ms_ > 0) {
      conn.set_io_deadline(deadline);
    }
    conn.authenticate_if_needed();
    conn.clear_io_deadline();
  } catch (...) {
    reset_connection(conn);
    conn.retry_after = std::chrono::steady_clock::now() +
                       std::chrono::milliseconds(kReconnectBackoffMs);
    throw;
  }
}

void RedisConnector::reset_connection(WorkerConn& conn) {
  {
    // Untrack before closing so shutdown_connections() cannot shut down a
    // reused fd number that belongs to someone else.
    std::lock_guard<std::mutex> lk(worker_fds_mu_);
    worker_fds_.erase(
        std::remove(worker_fds_.begin(), worker_fds_.end(), conn.fd),
        worker_fds_.end());
  }
  conn.close_socket();
}

template <typename Fn>
auto RedisConnector::run_command(WorkerConn& conn, Fn&& fn) -> decltype(fn()) {
  if (conn.fd < 0) {
    open_connection(conn);
  }
  try {
    return fn();
  } catch (const RedisReplyError&) {
    throw;
  } catch (...) {
    // Part of the reply is still unread, or the socket failed: the next
    // command must not read from this stream.
    reset_connection(conn);
    throw;
  }
}

void RedisConnector::do_single_get(WorkerConn& conn, const std::string& key,
                                   void* buf, size_t len, size_t chunk_size) {
  if (len != chunk_size) {
    throw std::runtime_error("buffer size mismatch");
  }

  run_command(conn, [&] {
    const std::string& size_header = conn.make_size_header(chunk_size);
    const std::string& key_header = conn.make_key_header(key);

    conn.send_multipart({{conn.get_prefix.data(), conn.get_prefix.size()},
                         {key_header.data(), key_header.size()}});

    // parse response in 3 steps

    // 1. recv size header. The first read stops at the length of a miss
    // ($-1\r\n), so a reply shorter than the expected header cannot block.
    // If the header is longer and those bytes match ('$' and four digits),
    // the reply is a bulk string of at least 1000 bytes, so the rest of the
    // header can be read in one call.
    const std::string_view expected(size_header);
    const size_t first_len =
        std::min(expected.size(), WorkerConn::null_bulk.size());
    char header[32];  // '$', up to 20 digits of a size_t, CRLF
    conn.recv_exactly(header, first_len);
    std::string_view first(header, first_len);
    if (first != expected.substr(0, first_len)) {
      std::string line = conn.recv_line(first);
      if (line == WorkerConn::null_bulk) {
        throw RedisReplyError("GET: key not found");
      }
      throw_unexpected_reply("GET", line);
    }
    conn.recv_exactly(header + first_len, expected.size() - first_len);
    if (std::string_view(header, expected.size()) != expected) {
      throw std::runtime_error("GET: size header mismatch");
    }

    // 2. recv KV Cache (payload) without parsing
    conn.recv_exactly(buf, len);

    // 3. recv trailer
    char trailer[WorkerConn::crlf_len];
    conn.recv_exactly(trailer, WorkerConn::crlf_len);
    if (std::memcmp(trailer, WorkerConn::crlf.data(), WorkerConn::crlf_len) !=
        0) {
      throw std::runtime_error("GET: trailer mismatch");
    }
  });
}

// RESP SET
void RedisConnector::do_single_set(WorkerConn& conn, const std::string& key,
                                   const void* buf, size_t len,
                                   size_t chunk_size) {
  // we only write exactly batch_chunk_num_bytes bytes (save_unfull_chunk must
  // be off)
  if (len != chunk_size) {
    throw std::runtime_error("buffer size mismatch");
  }

  run_command(conn, [&] {
    // build headers using reusable buffers
    const std::string& size_header = conn.make_size_header(chunk_size);
    const std::string& key_header = conn.make_key_header(key);

    // send SET cmd
    // iovec let's us combine pre-built parts and dynamic strings
    conn.send_multipart({{conn.set_prefix.data(), conn.set_prefix.size()},
                         {key_header.data(), key_header.size()},
                         {size_header.data(), size_header.size()},
                         {buf, len},
                         {WorkerConn::crlf.data(), WorkerConn::crlf_len}});

    // parse response which should be exactly +OK\r\n
    char response[WorkerConn::ok_response_len];
    conn.recv_exactly(response, WorkerConn::ok_response_len);
    std::string_view reply(response, WorkerConn::ok_response_len);
    if (reply != WorkerConn::ok_response) {
      throw_unexpected_reply("SET", conn.recv_line(reply));
    }
  });
}

// RESP EXISTS
bool RedisConnector::do_single_exists(WorkerConn& conn,
                                      const std::string& key) {
  return run_command(conn, [&] {
    // build key header using reusable buffer
    const std::string& key_header = conn.make_key_header(key);

    // send EXISTS cmd
    // iovec let's us combine pre-built parts and dynamic strings
    conn.send_multipart({{conn.exists_prefix.data(), conn.exists_prefix.size()},
                         {key_header.data(), key_header.size()}});

    // parse response (either :0\r\n or :1\r\n)
    char response[WorkerConn::exists_response_len];
    conn.recv_exactly(response, WorkerConn::exists_response_len);
    std::string_view reply(response, WorkerConn::exists_response_len);
    if (reply == WorkerConn::exists_one) {
      return true;
    }
    if (reply == WorkerConn::exists_zero) {
      return false;
    }
    throw_unexpected_reply("EXISTS", conn.recv_line(reply));
  });
}

// RESP DEL
bool RedisConnector::do_single_delete(WorkerConn& conn,
                                      const std::string& key) {
  return run_command(conn, [&] {
    // build key header using reusable buffer
    const std::string& key_header = conn.make_key_header(key);

    // send DEL cmd
    conn.send_multipart({{conn.del_prefix.data(), conn.del_prefix.size()},
                         {key_header.data(), key_header.size()}});

    // parse response (either :0\r\n or :1\r\n, same format as EXISTS)
    char response[WorkerConn::exists_response_len];
    conn.recv_exactly(response, WorkerConn::exists_response_len);
    std::string_view reply(response, WorkerConn::exists_response_len);
    if (reply == WorkerConn::exists_one) {
      return true;  // key was deleted
    }
    if (reply == WorkerConn::exists_zero) {
      return false;  // key did not exist
    }
    throw_unexpected_reply("DEL", conn.recv_line(reply));
  });
}

void RedisConnector::shutdown_connections() {
  std::lock_guard<std::mutex> lk(worker_fds_mu_);
  for (int fd : worker_fds_) {
    if (fd >= 0) {
      ::shutdown(fd, SHUT_RDWR);
    }
  }
}

}  // namespace connector
}  // namespace lmcache
