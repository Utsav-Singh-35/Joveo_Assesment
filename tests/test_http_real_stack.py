"""Exercise the real httpx stack against a local HTTP server: 429s, 5xx, timeouts, bad JSON."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from talent_scout import adzuna, config


@pytest.fixture
def server():
    """Local server that plays a script of (status, body, headers, delay) tuples, then repeats the last."""
    state = {"script": [], "hits": 0}

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            i = min(state["hits"], len(state["script"]) - 1)
            state["hits"] += 1
            status, body, headers, delay = state["script"][i]
            time.sleep(delay)
            try:
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body if isinstance(body, bytes) else json.dumps(body).encode())
            except (BrokenPipeError, ConnectionResetError):
                pass  # client gave up (timeout test)

        def log_message(self, *a):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{httpd.server_port}/x"
    yield state
    httpd.shutdown()


OK = (200, {"count": 1, "results": []}, {}, 0)


def test_real_429_with_retry_after_then_success(server):
    server["script"] = [(429, {}, {"Retry-After": "0"}, 0), (429, {}, {}, 0), OK]
    assert adzuna._get(server["url"], {}) == {"count": 1, "results": []}
    assert server["hits"] == 3


def test_real_500s_exhaust_retries(server):
    server["script"] = [(500, {}, {}, 0)]
    with pytest.raises(adzuna.JobsAPIError) as e:
        adzuna._get(server["url"], {})
    assert "HTTP 500" in str(e.value)
    assert server["hits"] == config.HTTP_RETRIES + 1


def test_real_timeout_is_retried_then_reported(server, monkeypatch):
    monkeypatch.setattr(config, "HTTP_TIMEOUT", 0.2)
    monkeypatch.setattr(config, "HTTP_RETRIES", 1)
    server["script"] = [(200, {}, {}, 0.6)]  # always slower than the timeout
    with pytest.raises(adzuna.JobsAPIError) as e:
        adzuna._get(server["url"], {})
    assert "network error" in str(e.value) and "Timeout" in str(e.value)


def test_real_timeout_then_recovery(server, monkeypatch):
    monkeypatch.setattr(config, "HTTP_TIMEOUT", 0.2)
    server["script"] = [(200, {}, {}, 0.6), OK]
    assert adzuna._get(server["url"], {})["count"] == 1


def test_real_invalid_json_and_client_error(server):
    server["script"] = [(200, b"<html>oops</html>", {}, 0)]
    with pytest.raises(adzuna.JobsAPIError, match="invalid JSON"):
        adzuna._get(server["url"], {})
    server["hits"] = 0
    server["script"] = [(400, {}, {}, 0)]
    with pytest.raises(adzuna.JobsAPIError, match="HTTP 400"):
        adzuna._get(server["url"], {})
    assert server["hits"] == 1  # client errors are not retried
