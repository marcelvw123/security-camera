"""Download a replay input over HTTPS using a validated public address."""

import http.client
import ipaddress
import socket
import ssl
import time
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit


def parse_replay_url(url):
    if len(url) > 8192 or any(char.isspace() or ord(char) < 32 for char in url) or '\\' in url:
        raise ValueError('Enter a valid direct HTTPS media URL.')
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise ValueError('Enter a valid direct HTTPS media URL.') from None
    if (parts.scheme != 'https' or not parts.hostname or parts.username is not None
            or parts.password is not None or port not in (None, 443) or parts.fragment):
        raise ValueError('Enter a direct HTTPS media URL without embedded credentials or a fragment.')
    return parts


def replay_url_suffix(url):
    return Path(unquote(parse_replay_url(url).path)).suffix.lower()


def validate_downloaded_media(path):
    with path.open('rb') as source:
        header = source.read(16)
    suffix = path.suffix
    if suffix in ('.jpg', '.jpeg'):
        valid = header.startswith(b'\xff\xd8\xff')
    elif suffix == '.png':
        valid = header.startswith(b'\x89PNG\r\n\x1a\n')
    elif suffix == '.avi':
        valid = header.startswith(b'RIFF') and header[8:12] == b'AVI '
    elif suffix == '.mkv':
        valid = header.startswith(b'\x1a\x45\xdf\xa3')
    else:
        valid = header[4:8] in (b'ftyp', b'moov', b'mdat', b'free', b'wide', b'skip')
    if not valid:
        raise ValueError('The linked file is not in the expected media format.')


class PublicHTTPSConnection(http.client.HTTPSConnection):
    def connect(self):
        addresses = socket.getaddrinfo(self.host, self.port, type=socket.SOCK_STREAM)
        public = []
        for family, kind, protocol, _, endpoint in addresses:
            ip = ipaddress.ip_address(endpoint[0])
            if isinstance(ip, ipaddress.IPv6Address) and (ip.ipv4_mapped or ip.sixtofour or ip.teredo):
                raise ValueError('Media URLs must resolve to public addresses.')
            if not ip.is_global or ip.is_multicast or ip.is_reserved:
                raise ValueError('Media URLs must resolve to public addresses.')
            public.append((family, kind, protocol, endpoint))
        for family, kind, protocol, endpoint in public[:4]:
            # Connect to the checked address directly. TLS still validates the original host.
            sock = socket.socket(family, kind, protocol)
            try:
                sock.settimeout(self.timeout)
                sock.connect(endpoint)
                self.sock = self.context.wrap_socket(sock, server_hostname=self.host)
                return
            except OSError:
                sock.close()
        raise OSError('Could not establish a public HTTPS connection.')

    def __init__(self, host, timeout):
        self.context = ssl.create_default_context()
        super().__init__(host, timeout=timeout, context=self.context)


def download_replay_url(url, output, max_bytes):
    deadline = time.monotonic() + 120
    for _ in range(5):
        parts = parse_replay_url(url)
        hostname = parts.hostname.encode('idna').decode('ascii')
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Media download timed out.')
        target = parts.path or '/'
        if parts.query:
            target += '?' + parts.query
        connection = PublicHTTPSConnection(hostname, timeout=min(10, remaining))
        try:
            connection.request('GET', target)
            with connection.getresponse() as response:
                if response.status in (301, 302, 303, 307, 308):
                    location = response.getheader('Location')
                    if not location:
                        raise OSError('Media redirect has no destination.')
                    url = urljoin(url, location)
                    continue
                if response.status != 200:
                    raise OSError('Media server did not return a file.')
                length = response.getheader('Content-Length')
                if length is not None and not 0 < int(length) <= max_bytes:
                    raise ValueError('Linked media exceeds the size or available disk limit.')
                total = 0
                while True:
                    if time.monotonic() >= deadline:
                        raise TimeoutError('Media download timed out.')
                    chunk = response.read1(min(65536, max_bytes - total + 1))
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError('Linked media exceeds the size or available disk limit.')
                    output.write(chunk)
                if not total or (length is not None and total != int(length)):
                    raise OSError('Media download was empty or incomplete.')
                return
        except http.client.HTTPException:
            raise OSError('Media server did not return a usable response.') from None
        finally:
            connection.close()
    raise OSError('Media URL redirected too many times.')
