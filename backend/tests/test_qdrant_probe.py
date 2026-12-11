import json
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from app.checks import probe_qdrant


def _serve(ready_status: int) -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/readyz":
                self.send_response(ready_status)
                self.end_headers()
            else:
                body = json.dumps({"title": "qdrant", "version": "9.9.9"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def ready_server() -> Iterator[str]:
    yield from _serve(200)


@pytest.fixture
def not_ready_server() -> Iterator[str]:
    yield from _serve(503)


def test_ready_reports_version(ready_server: str) -> None:
    assert probe_qdrant(ready_server) == ("OK", f"Qdrant 9.9.9 ready at {ready_server}")


def test_not_ready_reports_status_code(not_ready_server: str) -> None:
    status, message = probe_qdrant(not_ready_server)
    assert status == "FAIL"
    assert "not ready (HTTP 503)" in message


def test_unreachable_fails_with_hint() -> None:
    with socket.socket() as sock:  # grab a free port, then close it so nothing listens
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    status, message = probe_qdrant(f"http://127.0.0.1:{port}", timeout=1.0)
    assert status == "FAIL"
    assert "docker compose up -d" in message
