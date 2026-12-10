#!/usr/bin/env python3
"""Serve web/ locally with the exact response headers from vercel.json.

CSP violations then show up as console errors in the Playwright gate.
Usage: python3 tools/qa/serve_csp.py [port]
"""

from __future__ import annotations

import functools
import http.server
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
HEADERS = [(h["key"], h["value"]) for rule in json.loads((ROOT / "vercel.json").read_text())["headers"] for h in rule["headers"]]


class CSPHandler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".json": "application/json", ".woff2": "font/woff2"}

    def end_headers(self) -> None:
        for key, value in HEADERS:
            self.send_header(key, value)
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args) -> None:  # keep the gate output clean
        pass


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    handler = functools.partial(CSPHandler, directory=str(WEB))
    with http.server.ThreadingHTTPServer(("127.0.0.1", port), handler) as srv:
        print(f"serving {WEB} on http://127.0.0.1:{port}/ with {len(HEADERS)} vercel.json headers", flush=True)
        srv.serve_forever()


if __name__ == "__main__":
    main()
