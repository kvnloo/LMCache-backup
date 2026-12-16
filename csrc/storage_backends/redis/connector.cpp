// SPDX-License-Identifier: Apache-2.0

#include "connector.h"
#include <algorithm>
#include <fcntl.h>
#include <poll.h>
#include <cerrno>
#include <stdexcept>
#include <string_view>

namespace lmcache {
namespace connector {

namespace {

constexpr size_t kMaxRespLineLength = 1024 * 1024;

// How often a connect in progress looks at the stop flag.
constexpr int kConnectPollMs = 50;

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

}  // namespace

void WorkerConn::connect(const std::string& h, int p,
                         const std::function<bool()>& stopping) {
  host = h;
  port = p;

  // 1. create socket
  fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    throw std::runtime_error("failed to create socket");
  }

  // 2. resolve host
  struct addrinfo hints = {}, *result = nullptr;
  hints.ai_family = AF_INET;
  hints.ai_socktype = SOCK_STREAM;

  std::string port_str = std::to_string(p);
  int err = getaddrinfo(h.c_str(), port_str.c_str(), &hints, &result);

  if (err != 0) {
    close_socket();
    throw std::runtime_error(std::string("getaddrinfo failed: ") +
                             gai_strerror(err));
  }

  // 3. connect to host. Not a blocking connect(): towards an unreachable
  // server it only returns when the kernel gives up (minutes), and close()
  // cannot reach a socket that is not tracked yet. Wait in short polls and
  // look at the stop flag in between instead.
  const int flags = fcntl(fd, F_GETFL, 0);
  if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
    freeaddrinfo(result);
    close_socket();
    throw std::runtime_error("failed to set socket non-blocking");
  }
  int rc = ::connect(fd, result->ai_addr, result->ai_addrlen);
  freeaddrinfo(result);
  if (rc < 0 && errno != EINPROGRESS) {
    close_socket();
    throw std::runtime_error("connection failed");
  }
  while (rc < 0) {
    if (stopping && stopping()) {
      close_socket();
      throw std::runtime_error("connector is stopping");
    }
    struct pollfd pfd = {fd, POLLOUT, 0};
    const int n = ::poll(&pfd, 1, kConnectPollMs);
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
}

// call send multiple times until all the data is sent
void WorkerConn::send_all(const void* data, size_t len) {
  size_t sent_so_far = 0;
  const char* ptr = static_cast<const char*>(data);
  while (sent_so_far < len) {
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
                               std::string username, std::string password)
    : ConnectorBase(num_workers),
      host_(std::move(host)),
      port_(port),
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
  open_connection(conn);
  return conn;
}

void RedisConnector::open_connection(WorkerConn& conn) {
  if (is_stopping()) {
    throw std::runtime_error("connector is stopping");
  }
  conn.connect(host_, port_, [this] { return is_stopping(); });

  // Track the socket before AUTH so that close() can interrupt a server that
  // accepts the connection but never answers.
  {
    std::lock_guard<std::mutex> lk(worker_fds_mu_);
    // close() sets the stop flag before shutdown_connections() takes this
    // lock, so a socket that misses the shutdown pass is closed here instead.
    if (is_stopping()) {
      conn.close_socket();
      throw std::runtime_error("connector is stopping");
    }
    worker_fds_.push_back(conn.fd);
  }
  try {
    conn.authenticate_if_needed();
  } catch (...) {
    reset_connection(conn);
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
