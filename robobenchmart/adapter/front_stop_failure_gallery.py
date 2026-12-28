"""Serve only the read-only replay gallery and its verified videos on the private network."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import ipaddress
import json
from pathlib import Path
from secrets import compare_digest
from time import monotonic
from urllib.parse import urlsplit

from training_gallery_server import byte_range


class Gallery(BaseHTTPRequestHandler):
    def do_GET(self):
        self.serve(True)

    def do_HEAD(self):
        self.serve(False)

    def log_message(self, *args):
        return

    def serve(self, body):
        request = urlsplit(self.path).path.split("/", 2)
        if len(request) != 3 or request[0] or not compare_digest(request[1], self.server.token):
            self.send_error(404)
            return
        route = request[2]
        root = self.server.root
        if route == "status.json":
            status = {}
            for key in self.server.clips:
                file = root / "receipts" / f"{key}.json"
                if file.is_file():
                    data = json.loads(file.read_bytes())
                    status[key] = {k: data[k] for k in ("state", "frames", "fps") if k in data}
            self.payload(json.dumps(status).encode(), "application/json", body)
        elif route in {"", "manifest.json"}:
            file = root / ("index.html" if route == "" else route)
            self.payload(file.read_bytes(), "text/html; charset=utf-8" if not route else "application/json", body)
        elif route.startswith("media/") and route.endswith(".mp4"):
            key = route[6:-4]
            if key not in self.server.clips:
                self.send_error(404)
                return
            file = root / "receipts" / f"{key}.json"
            if not file.is_file() or json.loads(file.read_bytes())["state"] != "ready":
                self.send_error(404)
                return
            self.media(root / route, body)
        else:
            self.send_error(404)

    def payload(self, data, mime, body):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        if body:
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass

    def media(self, path, body):
        if not path.is_file() or path.is_symlink():
            self.send_error(404)
            return
        with path.open("rb") as stream:
            size = path.stat().st_size
            try:
                bounds = byte_range(self.headers.get("Range"), size)
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            start, end = bounds or (0, size - 1)
            length = end - start + 1
            self.send_response(206 if bounds else 200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(length))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("X-Content-Type-Options", "nosniff")
            if bounds:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if not body:
                return
            try:
                stream.seek(start)
                while length:
                    data = stream.read(min(length, 256 * 1024))
                    if not data:
                        break
                    self.wfile.write(data)
                    length -= len(data)
            except (BrokenPipeError, ConnectionResetError):
                pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--bind", required=True)
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--hours", type=int, default=12)
    a = p.parse_args()
    address = ipaddress.ip_address(a.bind)
    networks = ("192.0.2.190/8", "192.0.2.161/12", "192.0.2.53/16", "192.0.2.145/10")
    if not any(address in ipaddress.ip_network(net) for net in networks):
        p.error("A private interface is required")
    root = a.root.resolve(strict=True)
    token = (root / "access.token").read_text().strip()
    if len(token) != 32 or not all(c in "0123456789abcdef" for c in token):
        p.error("Expected the generated private preview token")
    with ThreadingHTTPServer((a.bind, a.port), Gallery) as server:
        server.root = root
        server.token = token
        server.clips = {item["id"] for item in json.loads((root / "manifest.json").read_bytes())["clips"]}
        server.timeout = 1
        print(f"http://{a.bind}:{server.server_port}/{token}/", flush=True)
        until = monotonic() + 3600 * a.hours
        while monotonic() < until:
            server.handle_request()


if __name__ == "__main__":
    main()
