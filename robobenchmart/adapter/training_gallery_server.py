"""Read-only LAN gallery; whitelist assets and support byte-range video seeking."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit


def byte_range(header, size):
    if header is None:
        return None
    match=re.fullmatch(r'bytes=(\d*)-(\d*)',header)
    if not match or not any(match.groups()):
        raise ValueError('Unsupported range')
    start,end=match.groups()
    if start:
        start=int(start);end=min(int(end),size-1) if end else size-1
    else:
        suffix=int(end)
        if suffix<=0:raise ValueError('Invalid suffix')
        start=max(0,size-suffix);end=size-1
    if start>=size or start>end:
        raise ValueError('Unsatisfiable range')
    return start,end


class Handler(BaseHTTPRequestHandler):
    def do_HEAD(self):
        self.serve(False)

    def do_GET(self):
        self.serve(True)

    def serve(self,body):
        route=unquote(urlsplit(self.path).path).lstrip('/') or 'index.html'
        allowed=route in ['index.html','manifest.json'] or re.fullmatch(
            r'media/(nivea|stars|nestle|slam)_\d{6}(_rgb\.mp4|_mask\.mp4|\.jpg)',route)
        if not allowed:
            self.send_error(404);return
        path=self.server.root/route
        if not path.is_file() or path.is_symlink():
            self.send_error(404);return
        mime={'.html':'text/html; charset=utf-8','.json':'application/json; charset=utf-8',
              '.mp4':'video/mp4','.jpg':'image/jpeg'}[path.suffix]
        try:
            with path.open('rb') as f:
                size=path.stat().st_size
                try:
                    bounds=byte_range(self.headers.get('Range'),size)
                except ValueError:
                    self.send_response(416);self.send_header('Content-Range',f'bytes */{size}')
                    self.send_header('Content-Length','0');self.end_headers();return
                start,end=bounds if bounds else (0,size-1)
                self.send_response(206 if bounds else 200)
                self.send_header('Content-Type',mime);self.send_header('Accept-Ranges','bytes')
                self.send_header('Content-Length',str(end-start+1))
                self.send_header('Cache-Control','no-store' if path.suffix in ['.html','.json'] else 'private, max-age=3600')
                self.send_header('X-Content-Type-Options','nosniff')
                if bounds:self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
                self.end_headers()
                if body:
                    f.seek(start);remaining=end-start+1
                    while remaining:
                        data=f.read(min(1024*1024,remaining))
                        if not data:break
                        self.wfile.write(data);remaining-=len(data)
        except (BrokenPipeError,ConnectionResetError):
            pass


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--bind',required=True);p.add_argument('--port',type=int,default=8782)
    args=p.parse_args();server=ThreadingHTTPServer((args.bind,args.port),Handler)
    server.root=args.root.resolve();print(f'http://{args.bind}:{args.port}/',flush=True)
    server.serve_forever()
