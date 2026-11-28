"""Built-in HTTP server for the real-time interactive VANET web visualizer."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from vanet_sim.models import SimConfig
from vanet_sim.simulator import VANETSimulator

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class _SimSession:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.config = SimConfig()
        self.sim = VANETSimulator(self.config)

    def reset(self, params: dict[str, Any]) -> dict:
        with self.lock:
            self.config = SimConfig(
                scenario=str(params.get("scenario", "highway")),
                protocol=str(params.get("protocol", "greedy")),
                num_vehicles=int(params.get("num_vehicles", 40)),
                min_speed=float(params.get("min_speed", 12.0)),
                max_speed=float(params.get("max_speed", 30.0)),
                shadowing_std_db=float(params.get("shadowing_std_db", 3.5)),
                max_range_m=float(params.get("max_range_m", 300.0)),
                packet_rate_hz=float(params.get("packet_rate_hz", 4.0)),
                duration=float(params.get("duration", 120.0)),
                seed=int(params.get("seed", 42)),
            )
            self.sim = VANETSimulator(self.config)
            return self.sim.snapshot()

    def step(self, ticks: int = 1) -> dict:
        with self.lock:
            for _ in range(max(1, min(ticks, 20))):
                self.sim.step()
            return self.sim.snapshot()

    def state(self) -> dict:
        with self.lock:
            return self.sim.snapshot()


def run_server(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start the interactive VANET visualizer web server."""
    session = _SimSession()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep console clean

        def _send_json(self, payload: dict, status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/" or path == "/index.html":
                html_file = WEB_DIR / "index.html"
                body = html_file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/state":
                self._send_json(session.state())
                return
            if path == "/api/step":
                self._send_json(session.step(1))
                return
            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                data = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                self._send_json({"error": "Invalid JSON"}, status=400)
                return

            if path == "/api/reset":
                try:
                    self._send_json(session.reset(data))
                except ValueError as exc:
                    self._send_json({"error": str(exc)}, status=400)
                return
            if path == "/api/step":
                self._send_json(session.step(int(data.get("ticks", 1))))
                return
            self._send_json({"error": "Not found"}, status=404)

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"VANET Visualizer running at http://{host}:{port}  (Press Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        server.server_close()
