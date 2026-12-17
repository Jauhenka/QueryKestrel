"""Restricted local HTTP CONNECT proxy with validated, pinned DNS destinations."""

import ipaddress
import select
import socket
import socketserver
import threading
from urllib.parse import urlsplit

from querykestrel.security import validate_url


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(8)
        try:
            line = self.rfile.readline(8193)
            if len(line) > 8192:
                return
            method, target, version = line.decode("iso-8859-1").strip().split(" ", 2)
            if method not in ("GET", "HEAD", "CONNECT"):
                self.wfile.write(b"HTTP/1.1 405 Method Not Allowed\r\n\r\n")
                return
            headers = []
            size = 0
            while True:
                h = self.rfile.readline(8193)
                size += len(h)
                if size > 32768 or not h:
                    return
                if h in (b"\r\n", b"\n"):
                    break
                if not h.lower().startswith((b"proxy-", b"connection:", b"upgrade:")):
                    headers.append(h)
            url = ("https://" + target) if method == "CONNECT" else target
            host, port = validate_url(url, resolve=False, test_endpoints=self.server.test_endpoints)
            if not self.server.allowed(url):
                raise ValueError("BLOCKED_SOURCE")
            addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            ips = {info[4][0] for info in addresses}
            if (host, port) not in self.server.test_endpoints and (
                not ips or any(not ipaddress.ip_address(ip).is_global for ip in ips)
            ):
                raise ValueError("PRIVATE_DESTINATION")
            ip = next(iter(ips))
            upstream = socket.create_connection((ip, port), timeout=8)
            with upstream:
                if method == "CONNECT":
                    self.wfile.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                    self.wfile.flush()
                else:
                    parsed = urlsplit(url)
                    path = (parsed.path or "/") + ("?" + parsed.query if parsed.query else "")
                    upstream.sendall(
                        (method + " " + path + " " + version + "\r\n").encode("iso-8859-1")
                        + b"".join(headers)
                        + b"Connection: close\r\n\r\n"
                    )
                self.connection.setblocking(False)
                upstream.setblocking(False)
                total = 0
                while total < 12 * 1024 * 1024:
                    ready, _, _ = select.select([self.connection, upstream], [], [], 20)
                    if not ready:
                        break
                    for sock in ready:
                        try:
                            block = sock.recv(65536)
                        except (BlockingIOError, OSError):
                            return
                        if not block:
                            return
                        total += len(block)
                        other = upstream if sock is self.connection else self.connection
                        other.setblocking(True)
                        try:
                            other.sendall(block)
                        finally:
                            other.setblocking(False)
        except Exception:
            try:
                self.wfile.write(b"HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n")
            except Exception:
                pass


class PublicProxy:
    def __init__(self, allowed=lambda url: True, test_endpoints=frozenset()):
        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True
            slots = threading.BoundedSemaphore(12)

            def process_request(self, request, client_address):
                if not self.slots.acquire(blocking=False):
                    self.shutdown_request(request)
                    return
                try:
                    super().process_request(request, client_address)
                except BaseException:
                    self.slots.release()
                    raise

            def process_request_thread(self, request, client_address):
                try:
                    super().process_request_thread(request, client_address)
                finally:
                    self.slots.release()

        self.server = Server(("127.0.0.1", 0), _Handler)
        self.server.allowed = allowed
        self.server.test_endpoints = test_endpoints
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def address(self):
        return "http://127.0.0.1:" + str(self.server.server_address[1])

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
