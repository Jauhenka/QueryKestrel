"""Public destinations only; DNS answers are checked before any connection."""

import ipaddress
import socket
from urllib.parse import urlsplit


def validate_url(url, resolve=True, test_endpoints=frozenset()):
    if not isinstance(url, str) or len(url) > 4096 or any(ord(c) < 32 for c in url):
        raise ValueError("INVALID_URL")
    try:
        p = urlsplit(url)
        host = p.hostname
        port = p.port or (443 if p.scheme == "https" else 80)
    except (ValueError, TypeError):
        raise ValueError("INVALID_URL")
    if p.scheme not in ("http", "https") or not host or p.username or p.password:
        raise ValueError("INVALID_URL")
    if p.path.lower().endswith(
        (".exe", ".dll", ".msi", ".bat", ".cmd", ".ps1", ".sh", ".apk", ".dmg", ".scr", ".jar")
    ):
        raise ValueError("EXECUTABLE_DOWNLOAD_BLOCKED")
    if host.lower() in ("localhost", "localhost.localdomain") or host.lower().endswith(
        (".localhost", ".local", ".internal")
    ):
        raise ValueError("PRIVATE_DESTINATION")
    if (host, port) in test_endpoints:
        return host, port
    try:
        addr = ipaddress.ip_address(host)
        if not addr.is_global:
            raise ValueError("PRIVATE_DESTINATION")
    except ValueError as exc:
        if str(exc) == "PRIVATE_DESTINATION":
            raise
        if resolve:
            try:
                ips = {x[4][0] for x in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)}
            except socket.gaierror:
                raise ValueError("DNS_FAILURE")
            if not ips or any(not ipaddress.ip_address(ip).is_global for ip in ips):
                raise ValueError("PRIVATE_DESTINATION")
    return host, port
