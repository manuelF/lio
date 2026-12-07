#!/usr/bin/env python3
"""Zero-dependency HTTP/1.1 Range-capable (206 Partial Content) threaded static server
for the LIO-JAX Quantum Dynamics Showcase (`py/neural_tddft_artifacts/`).

Usage:
    python3 py/neural_tddft_artifacts/serve.py [port]
    # Defaults to port 8000; opens http://127.0.0.1:8000/index.html

Why this beats plain `python3 -m http.server`:
  - Supports HTTP `Range: bytes=...` (`206 Partial Content`) so HTML5 `<video>` streams
    seek smoothly and never stall browser sockets across multiple tabs!
  - Uses `ThreadingHTTPServer` with `HTTP/1.1` keep-alive and clean socket teardown.
"""

from __future__ import annotations

from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import re
import sys

ROOT_DIR = Path(__file__).resolve().parent


class RangeRequestHandler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(ROOT_DIR), **kwargs)

    def send_head(self):
        path = self.translate_path(self.path)
        if os.path.isdir(path):
            return super().send_head()
        ctype = self.guess_type(path)
        try:
            f = open(path, "rb")
        except OSError:
            self.send_error(404, "File not found")
            return None

        try:
            fs = os.fstat(f.fileno())
            size = fs.st_size
            range_hdr = self.headers.get("Range")
            if range_hdr:
                m = re.match(r"bytes=(\d*)-(\d*)", range_hdr.strip())
                if m:
                    s_str, e_str = m.groups()
                    start = int(s_str) if s_str else 0
                    end = int(e_str) if e_str else size - 1
                    end = min(end, size - 1)
                    if start > end or start >= size:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        f.close()
                        return None
                    length = end - start + 1
                    self.send_response(206)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(length))
                    self.send_header("Last-Modified", self.date_time_string(fs.st_mtime))
                    self.end_headers()
                    f.seek(start)
                    self._range_remaining = length
                    return f

            self._range_remaining = None
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(size))
            self.send_header("Last-Modified", self.date_time_string(fs.st_mtime))
            self.end_headers()
            return f
        except Exception:
            f.close()
            raise

    def copyfile(self, source, outputfile):
        rem = getattr(self, "_range_remaining", None)
        if rem is None:
            try:
                super().copyfile(source, outputfile)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        bufsize = 64 * 1024
        try:
            while rem > 0:
                chunk = source.read(min(bufsize, rem))
                if not chunk:
                    break
                outputfile.write(chunk)
                rem -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    srv = ThreadingHTTPServer(("127.0.0.1", port), RangeRequestHandler)
    print(f"Serving LIO-JAX Showcase ({ROOT_DIR}) with HTTP/1.1 Range support at:")
    print(f"  http://127.0.0.1:{port}/index.html")
    print(f"  http://127.0.0.1:{port}/quantum_magnetoreception.html")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
