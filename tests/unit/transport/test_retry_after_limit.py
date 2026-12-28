"""A server's Retry-After must not hold up a request for longer than allowed.

These run the real requests/urllib3 stack against a local server, because the
waiting happens inside urllib3. Its sleep is replaced, so nothing really waits.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock, patch

import pytest

from noveum_trace.core.config import Config, TransportConfig
from noveum_trace.transport.http_transport import HttpTransport
from noveum_trace.utils.exceptions import ConfigurationError, TransportError

pytestmark = pytest.mark.disable_transport_mocking


@pytest.fixture
def server():
    """A local API that gives the queued answers, repeating the last one."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            answers = self.server.answers
            status, retry_after = answers.pop(0) if len(answers) > 1 else answers[0]
            self.server.request_count += 1
            self.send_response(status)
            if retry_after is not None:
                self.send_header("Retry-After", retry_after)
            self.send_header("Content-Length", str(len(self.server.body)))
            self.end_headers()
            self.wfile.write(self.server.body)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.answers = []
    httpd.body = b"{}"
    httpd.request_count = 0
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield httpd
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture
def sleeps():
    """Seconds urllib3 would have slept, in order."""
    slept = []
    clock = Mock(wraps=time, sleep=slept.append)
    with patch("urllib3.util.retry.time", clock):
        yield slept


def make_transport(server, **transport_args) -> HttpTransport:
    config = Config.from_dict(
        {
            "api_key": "test-key",
            "project": "p",
            "transport": {
                "endpoint": f"http://127.0.0.1:{server.server_port}/api",
                "retry_backoff": 0,
                **transport_args,
            },
        }
    )
    with patch("noveum_trace.transport.http_transport.BatchProcessor"):
        transport = HttpTransport(config)
    return transport


def send(transport: HttpTransport) -> None:
    transport._post_trace_request([{"trace_id": "t", "spans": []}])


def test_a_long_retry_after_fails_at_once_and_says_why(server, sleeps):
    server.answers = [(429, "7200")]

    with patch("noveum_trace.transport.http_transport.log_error_always") as log:
        with pytest.raises(TransportError, match="Rate limit exceeded"):
            send(make_transport(server))

    assert sleeps == []
    assert server.request_count == 1
    message = log.call_args_list[0].args[1]
    assert "asked to wait 7200s" in message
    assert "max_retry_wait" in message


def test_a_short_retry_after_is_still_honoured(server, sleeps):
    server.answers = [(429, "7"), (200, None)]

    send(make_transport(server))

    assert sleeps == [7]
    assert server.request_count == 2


@pytest.mark.parametrize("seconds_left", [1, 31, 45, 60])
def test_a_per_minute_limit_is_waited_out_and_the_data_sent(
    server, sleeps, seconds_left
):
    """Noveum's request limits reset every 60 seconds."""
    server.answers = [(429, str(seconds_left)), (200, None)]

    send(make_transport(server))

    assert sleeps == [seconds_left]
    assert server.request_count == 2


def refuse_with(server, code: str, message: str, retry_after: str) -> str:
    """Send a trace that is refused, and return everything that was logged."""
    server.answers = [(429, retry_after)]
    server.body = json.dumps({"error": {"code": code, "message": message}}).encode()
    with patch("noveum_trace.transport.http_transport.log_error_always") as log:
        with pytest.raises(TransportError, match="Rate limit exceeded") as error:
            send(make_transport(server))
    assert code in str(error.value)
    return "\n".join(call.args[1] for call in log.call_args_list)


def test_a_used_up_quota_is_logged_as_that_and_not_as_a_bad_key(server, sleeps):
    message = "You have used 1,000 of 1,000 spans for this billing period."

    logged = refuse_with(server, "SPAN_QUOTA_EXCEEDED", message, "1209600")

    assert f"SPAN_QUOTA_EXCEEDED: {message}" in logged
    assert "API key" not in logged
    assert "NOVEUM_API_KEY" not in logged


def test_a_lockout_points_at_the_api_key(server, sleeps):
    logged = refuse_with(server, "RATE_LIMIT_EXCEEDED", "Too many requests.", "900")

    assert "Too many requests." in logged
    assert "check NOVEUM_API_KEY" in logged


def test_a_per_minute_limit_does_not_blame_the_api_key(server, sleeps):
    logged = refuse_with(server, "RATE_LIMIT_EXCEEDED", "Too many requests.", "50")

    assert "Too many requests." in logged
    assert "NOVEUM_API_KEY" not in logged


def test_the_limit_covers_all_retries_of_a_request_together(server, sleeps):
    server.answers = [(429, "40")]

    with pytest.raises(TransportError, match="Rate limit exceeded"):
        send(make_transport(server))

    assert sleeps == [40]
    assert server.request_count == 2


def test_each_request_gets_the_whole_limit(server, sleeps):
    server.answers = [(429, "40"), (200, None), (429, "40"), (200, None)]
    transport = make_transport(server)

    send(transport)
    send(transport)

    assert sleeps == [40, 40]


def test_a_503_with_a_long_retry_after_is_limited_too(server, sleeps):
    server.answers = [(503, "3600")]

    with pytest.raises(TransportError):
        send(make_transport(server))

    assert sleeps == []
    assert server.request_count == 1


def test_failures_without_retry_after_use_all_attempts_as_before(server, sleeps):
    server.answers = [(503, None)]

    with pytest.raises(TransportError):
        send(make_transport(server))

    assert server.request_count == 4


@pytest.mark.parametrize("upload", ["_send_single_audio", "_send_single_image"])
def test_uploads_are_limited_too(server, sleeps, upload):
    server.answers = [(429, "900")]
    item = {
        "audio_uuid": "u",
        "image_uuid": "u",
        "audio_data": b"x",
        "image_data": b"x",
        "trace_id": "t",
        "span_id": "s",
        "metadata": {},
    }

    with pytest.raises(TransportError, match="Rate limit exceeded"):
        getattr(make_transport(server), upload)(item)

    assert sleeps == []
    assert server.request_count == 1


def test_the_limit_can_be_changed(server, sleeps):
    server.answers = [(429, "80"), (200, None)]

    send(make_transport(server, max_retry_wait=90))

    assert sleeps == [80]


def test_a_raised_limit_holds_for_every_retry(server, sleeps):
    server.answers = [(429, "50"), (429, "50"), (200, None)]

    send(make_transport(server, max_retry_wait=110))

    assert sleeps == [50, 50]
    assert server.request_count == 3


@pytest.mark.parametrize("limit", [60, 21600])
def test_a_wait_over_six_hours_is_checked_as_the_server_sent_it(server, sleeps, limit):
    """urllib3 2.x caps Retry-After at 21600 seconds by default."""
    server.answers = [(429, "86400")]

    with patch("noveum_trace.transport.http_transport.log_error_always") as log:
        with pytest.raises(TransportError):
            send(make_transport(server, max_retry_wait=limit))

    assert sleeps == []
    assert server.request_count == 1
    assert "asked to wait 86400s" in log.call_args_list[0].args[1]


def test_zero_never_waits_on_retry_after(server, sleeps):
    server.answers = [(429, "1")]

    with pytest.raises(TransportError):
        send(make_transport(server, max_retry_wait=0))

    assert sleeps == []


def test_the_setting_is_exported_and_checked():
    config = Config.create(api_key="k", project="p")
    assert config.to_dict()["transport"]["max_retry_wait"] == 60

    for bad in (-1, float("nan")):
        with pytest.raises(ConfigurationError, match="max_retry_wait"):
            Config.from_dict({"api_key": "k", "transport": {"max_retry_wait": bad}})


def test_positional_transport_arguments_keep_their_meaning():
    transport = TransportConfig(
        "https://example.com/api", 30, 3, 1.0, 50, 2.0, 1000, 8388608, True
    )

    assert transport.batch_size == 50
    assert transport.max_request_bytes == 8388608
    assert transport.compression is True
    assert transport.max_retry_wait == 60
