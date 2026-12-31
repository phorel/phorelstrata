"""Where an image of a request may come from: checks on image URLs and local paths (serve/server.py's Vision uses them)."""
from __future__ import annotations

import errno
import http.client
import ipaddress
import os
import re
import socket
import ssl
import stat
import sys
from pathlib import Path


def _srv():
    """The running server module (started as a script or imported): network_path() and the names tests patch live there."""
    main = sys.modules.get("__main__")
    if hasattr(main, "_resolve_public_image_addrs"):
        return main
    return sys.modules["serve.server"]


IMAGE_URL_MAX = 32 << 20        # an image URL is read up to this (the web app attaches pictures of up to 20 MB)
IMAGE_URL_MAX_REDIRECTS = 5
IMAGE_URL_CONNECT_TIMEOUT = 15.0
IMAGE_URL_READ_TIMEOUT = 30.0
IMAGE_URL_TIMEOUT = 60.0
IMAGE_URL_CHUNK_BYTES = 65536

_NON_PUBLIC_IMAGE_V4 = (
    ipaddress.IPv4Network("0.0.0.0/8"),          # unspecified / "this" network
    ipaddress.IPv4Network("10.0.0.0/8"),         # RFC 1918 private
    ipaddress.IPv4Network("100.64.0.0/10"),      # RFC 6598 CGNAT / shared address space
    ipaddress.IPv4Network("127.0.0.0/8"),        # loopback
    ipaddress.IPv4Network("169.254.0.0/16"),     # link-local / cloud instance metadata (IMDS)
    ipaddress.IPv4Network("172.16.0.0/12"),      # RFC 1918 private
    ipaddress.IPv4Network("192.0.0.0/24"),       # IETF protocol assignments
    ipaddress.IPv4Network("192.0.2.0/24"),       # TEST-NET-1
    ipaddress.IPv4Network("192.168.0.0/16"),     # RFC 1918 private
    ipaddress.IPv4Network("198.18.0.0/15"),      # benchmarking
    ipaddress.IPv4Network("198.51.100.0/24"),    # TEST-NET-2
    ipaddress.IPv4Network("203.0.113.0/24"),     # TEST-NET-3
    ipaddress.IPv4Network("224.0.0.0/4"),        # multicast
    ipaddress.IPv4Network("240.0.0.0/4"),        # reserved / broadcast
)
_NON_PUBLIC_IMAGE_V6 = (
    ipaddress.IPv6Network("::/128"),             # unspecified
    ipaddress.IPv6Network("::1/128"),            # loopback
    ipaddress.IPv6Network("64:ff9b::/96"),       # NAT64 well-known prefix
    ipaddress.IPv6Network("64:ff9b:1::/48"),     # NAT64 local-use prefix
    ipaddress.IPv6Network("100::/64"),           # discard
    ipaddress.IPv6Network("2001:db8::/32"),      # documentation
    ipaddress.IPv6Network("fc00::/7"),           # unique local (ULA)
    ipaddress.IPv6Network("fe80::/10"),          # link-local
    ipaddress.IPv6Network("ff00::/8"),           # multicast
)
_URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


def _is_data_url(source: str) -> bool:
    return isinstance(source, str) and source.lower().startswith("data:")


def _is_http_url(source: str) -> bool:
    return isinstance(source, str) and source.lower().startswith(("http://", "https://"))


def _is_tool_media_ref(source: str) -> bool:
    return isinstance(source, str) and source.startswith("strata-tool-media:")


def _is_vision_shm_url(source: str) -> bool:
    return isinstance(source, str) and source.startswith("vision_shm://")


def _is_public_image_ip(addr) -> bool:
    """True only when `addr` is a globally routable unicast IP (rejects private, loopback, link-local/IMDS,
    CGNAT, multicast, reserved, unspecified, NAT64, Teredo, scoped IPv6, and non-public IPv4-mapped IPv6)."""
    if isinstance(addr, str):
        if "%" in addr:
            return False
        try:
            addr = ipaddress.ip_address(addr)
        except ValueError:
            return False
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None:
            return _is_public_image_ip(addr.ipv4_mapped)
        if addr.sixtofour is not None:
            return _is_public_image_ip(addr.sixtofour)
        if addr.teredo is not None:
            return False
        if any(addr in net for net in _NON_PUBLIC_IMAGE_V6):
            return False
    else:
        if any(addr in net for net in _NON_PUBLIC_IMAGE_V4):
            return False
    return (
        addr.is_global
        and not addr.is_private
        and not addr.is_loopback
        and not addr.is_link_local
        and not addr.is_multicast
        and not addr.is_reserved
        and not addr.is_unspecified
    )


def _resolve_public_image_addrs(hostname: str, port: int) -> list[tuple]:
    """Resolve `hostname:port` and verify every returned IP is globally routable before any socket connects.
    IP literals are validated directly without invoking DNS."""
    if "%" in hostname:
        raise ValueError("the image URL points to a non-public address, which is not allowed")
    try:
        literal = ipaddress.ip_address(hostname)
    except ValueError:
        literal = None
    if literal is not None:
        if not _srv()._is_public_image_ip(literal):
            raise ValueError("the image URL points to a non-public address, which is not allowed")
        if isinstance(literal, ipaddress.IPv6Address):
            return [(socket.AF_INET6, socket.SOCK_STREAM, 0, "", (str(literal), port, 0, 0))]
        return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (str(literal), port))]
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except OSError as e:
        raise ValueError(f"the image URL could not be read: {e}") from None
    if not infos:
        raise ValueError("the image URL host could not be resolved")
    out: list[tuple] = []
    seen: set[tuple] = set()
    for info in infos:
        family, socktype, proto, canon, sockaddr = info
        ip = sockaddr[0]
        if not _srv()._is_public_image_ip(ip):
            raise ValueError("the image URL points to a non-public address, which is not allowed")
        key = (family, socktype, proto, sockaddr)
        if key not in seen:
            seen.add(key)
            out.append((family, socktype, proto, canon, sockaddr))
    return out


def _connect_pinned_addrs(addrs: list[tuple], timeout: float) -> socket.socket:
    """Connect directly to one of the pre-validated resolved socket addresses without a second DNS lookup."""
    last_err: OSError | None = None
    for family, socktype, proto, _canon, sockaddr in addrs:
        sock = None
        try:
            sock = socket.socket(family, socktype, proto)
            sock.settimeout(timeout)
            sock.connect(sockaddr)
            return sock
        except OSError as e:
            last_err = e
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
    raise last_err or OSError("could not connect to image URL host")


class _PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, host: str, port: int, addrs: list[tuple], timeout: float):
        super().__init__(host, port=port, timeout=timeout)
        self._pinned_addrs = addrs

    def connect(self):
        self.sock = _srv()._connect_pinned_addrs(self._pinned_addrs, self.timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host: str, port: int, addrs: list[tuple], timeout: float, context: ssl.SSLContext):
        super().__init__(host, port=port, timeout=timeout, context=context)
        self._pinned_addrs = addrs

    def connect(self):
        raw_sock = _srv()._connect_pinned_addrs(self._pinned_addrs, self.timeout)
        try:
            self.sock = self._context.wrap_socket(raw_sock, server_hostname=self.host)
        except Exception:
            try:
                raw_sock.close()
            except OSError:
                pass
            raise


def image_dirs_of(*values) -> list[Path]:
    """Normalize opt-in allowlisted local directories for HTTP API image paths (default empty = disabled)."""
    out: list[Path] = []
    seen: set[str] = set()
    for value in values:
        if value is None or value == "" or value == []:
            continue
        items = [value] if isinstance(value, (str, Path)) else value
        if not isinstance(items, (list, tuple)) or not all(isinstance(x, (str, Path)) for x in items):
            raise ValueError("allow_image_dirs: expected a directory path or a list of directory paths")
        for raw in items:
            s = str(raw).strip()
            if not s or "\x00" in s or _srv().network_path(s):
                raise ValueError(f"allow_image_dirs: {raw!r} is not a valid local directory path")
            resolved = os.path.realpath(os.path.expanduser(s))
            key = os.path.normcase(resolved)
            if key not in seen:
                seen.add(key)
                out.append(Path(resolved))
    return out


def _parse_local_image_path(source: str) -> str:
    """Extract a local filesystem path from `source` without touching the filesystem, rejecting network paths
    and non-file URI schemes."""
    if not isinstance(source, str) or not source or "\x00" in source:
        raise ValueError("an image must be a data: URL, an http(s) URL or a local file path")
    is_file_uri = source.lower().startswith("file://")
    if not is_file_uri and _URL_SCHEME_RE.match(source):
        raise ValueError("an image must be a data: URL, an http(s) URL or a local file path")
    path = source[7:] if is_file_uri else source
    # refused before anything looks at the path: file://host/share/x.png is \\host\share\x.png ("file://C:/x.png",
    # a drive, is a client's spelling of file:///C:/x.png)
    host = re.split(r"[/\\]", path, maxsplit=1)[0] if is_file_uri else ""
    if _srv().network_path(path) or host and not re.fullmatch(r"[A-Za-z]:|localhost", host, re.IGNORECASE):
        raise ValueError("an image file must be on this computer: network paths (\\\\host\\share, //host/share, "
                         "file://host/...) are not read")
    if is_file_uri and host.lower() == "localhost" and path[len(host):len(host) + 1] in ("/", "\\"):
        path = path[len(host):]
    if not path or "\x00" in path:
        raise ValueError("an image must be a data: URL, an http(s) URL or a local file path")
    return path


def _validate_local_image_path(source: str, *, allowed_dirs: list[Path]) -> str:
    """Verify a local image path resolves strictly inside one of `allowed_dirs` without probing whether paths
    outside `allowed_dirs` exist."""
    path = _parse_local_image_path(source)
    real_target = Path(os.path.normcase(os.path.realpath(path)))
    inside = False
    for d in allowed_dirs:
        base = Path(os.path.normcase(os.path.realpath(str(d))))
        try:
            if real_target != base and real_target.is_relative_to(base):
                inside = True
                break
        except ValueError:
            continue
    if not inside:
        raise ValueError("local image file path is not inside an allowed image directory")
    try:
        lst = os.lstat(path)
    except FileNotFoundError:
        return path
    except OSError:
        return path
    if stat.S_ISLNK(lst.st_mode):
        raise ValueError("local image symlinks are not allowed")
    return path


def _read_local_image_file(path: str, *, max_bytes: int | None = None) -> bytes:
    """Safely read a regular local image file without following symlinks at the target, checking size via fstat
    before reading and capping the read at `max_bytes` (default IMAGE_URL_MAX)."""
    limit = _srv().IMAGE_URL_MAX if max_bytes is None else max_bytes
    too_big = (f"the image file is over {limit >> 20} MiB" if limit >= (1 << 20)
               else f"the image file is over {limit} bytes")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    if not hasattr(os, "O_NOFOLLOW"):
        try:
            lst = os.lstat(path)
        except (FileNotFoundError, NotADirectoryError):
            raise ValueError("an image must be a data: URL, an http(s) URL or a local file path") from None
        except OSError as e:
            raise ValueError(f"the image could not be read from {path} ({e})") from None
        if stat.S_ISLNK(lst.st_mode):
            raise ValueError("the image could not be read: symlinks are not allowed")
        if not stat.S_ISREG(lst.st_mode):
            raise ValueError("an image must be a data: URL, an http(s) URL or a local file path")
    try:
        fd = os.open(path, flags)
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
        raise ValueError("an image must be a data: URL, an http(s) URL or a local file path") from None
    except OSError as e:
        if e.errno == errno.ELOOP:
            raise ValueError("the image could not be read: symlinks are not allowed") from None
        raise ValueError(f"the image could not be read from {path} ({e})") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            os.close(fd)
            fd = -1
            raise ValueError("an image must be a data: URL, an http(s) URL or a local file path")
        if st.st_size > limit:
            os.close(fd)
            fd = -1
            raise ValueError(too_big)
        buf = bytearray()
        fp = os.fdopen(fd, "rb")
        fd = -1
        with fp:
            while True:
                need = (limit + 1) - len(buf)
                if need <= 0:
                    raise ValueError(too_big)
                chunk = fp.read(min(_srv().IMAGE_URL_CHUNK_BYTES, need))
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) > limit:
                    raise ValueError(too_big)
        return bytes(buf)
    except ValueError:
        raise
    except OSError as e:
        raise ValueError(f"the image could not be read from {path} ({e})") from None
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
