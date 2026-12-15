"""
Regression tests for span/trace status handling on exit.

Bug 1: context managers overwrote a status the user set inside the block with
OK on clean exit.
Bug 2: a finished trace whose spans failed exported status "ok" and
error_count 0, because spans finished through ``client.finish_span()`` were
never counted.
"""

from contextlib import contextmanager
from typing import Any

import pytest

import noveum_trace
from noveum_trace import (
    create_child_span,
    trace_agent_operation,
    trace_batch_operation,
    trace_llm_call,
    trace_operation,
    trace_pipeline_stage,
)
from noveum_trace.core.span import SpanStatus
from noveum_trace.core.trace import Trace


@pytest.fixture
def client():
    noveum_trace.shutdown()  # init() is a no-op if a client is already set
    noveum_trace.init(api_key="test-key", project="status-tests")
    client = noveum_trace.get_client()
    client.transport.export_trace.reset_mock()
    yield client
    noveum_trace.shutdown()


def _exported(client) -> list[dict[str, Any]]:
    """Return the payload dicts of every trace handed to the transport."""
    return [c.args[0].to_dict() for c in client.transport.export_trace.call_args_list]


def _span(client, name: str) -> dict[str, Any]:
    for trace in _exported(client):
        for span in trace["spans"]:
            if span["name"] == name:
                return span
    raise AssertionError(f"span {name!r} not exported")


@contextmanager
def _child_span(name: str):
    with trace_operation("parent") as parent:
        with create_child_span(parent, name) as child:
            yield child


# (factory, exported span name)
CONTEXT_MANAGERS = [
    pytest.param(lambda: trace_operation("op"), "op", id="trace_operation"),
    pytest.param(
        lambda: trace_llm_call(model="gpt-4", provider="openai", operation="chat"),
        "llm.chat",
        id="trace_llm_call",
    ),
    pytest.param(
        lambda: trace_agent_operation(agent_type="researcher", operation="search"),
        "agent.search",
        id="trace_agent_operation",
    ),
    pytest.param(
        lambda: trace_batch_operation("batch", 3), "batch.batch", id="trace_batch"
    ),
    pytest.param(
        lambda: trace_pipeline_stage("stage", pipeline_id="p", stage_index=0),
        "pipeline.stage",
        id="trace_pipeline_stage",
    ),
    pytest.param(lambda: _child_span("child"), "child", id="create_child_span"),
]


class TestContextManagerStatusOnExit:
    @pytest.mark.parametrize("factory,name", CONTEXT_MANAGERS)
    def test_explicit_error_survives_clean_exit(self, client, factory, name):
        with factory() as span:
            span.set_status(SpanStatus.ERROR, "handled failure")

        exported = _span(client, name)
        assert exported["status"] == "error"
        assert exported["status_message"] == "handled failure"

    @pytest.mark.parametrize("factory,name", CONTEXT_MANAGERS)
    def test_explicit_ok_with_message_survives_clean_exit(self, client, factory, name):
        with factory() as span:
            span.set_status(SpanStatus.OK, "done with warnings")

        exported = _span(client, name)
        assert exported["status"] == "ok"
        assert exported["status_message"] == "done with warnings"

    @pytest.mark.parametrize("factory,name", CONTEXT_MANAGERS)
    def test_unset_becomes_ok(self, client, factory, name):
        with factory():
            pass

        exported = _span(client, name)
        assert exported["status"] == "ok"
        assert exported["status_message"] is None

    @pytest.mark.parametrize("factory,name", CONTEXT_MANAGERS)
    def test_escaping_exception_becomes_error(self, client, factory, name):
        with pytest.raises(RuntimeError):
            with factory() as span:
                span.set_status(SpanStatus.OK, "looked fine")
                raise RuntimeError("boom")

        exported = _span(client, name)
        assert exported["status"] == "error"
        assert exported["status_message"] == "boom"

    def test_handled_failure_marks_auto_trace_as_error(self, client):
        """The reported repro: the exported trace reflects the handled failure."""
        with trace_operation("x") as span:
            span.set_status(SpanStatus.ERROR, "handled failure")

        (trace,) = _exported(client)
        assert trace["spans"][0]["status"] == "error"
        assert trace["status"] == "error"
        assert trace["status_message"] == "handled failure"
        assert trace["error_count"] == 1


class TestTraceStatusFromSpans:
    def test_spans_finished_via_client_count_as_errors(self, client):
        with client.create_contextual_trace("t"):
            with client.create_contextual_span("root") as root:
                with client.create_contextual_span("ok_child"):
                    pass
                with pytest.raises(ValueError):
                    with client.create_contextual_span("failing_child"):
                        raise ValueError("tool exploded")
                root.set_status(SpanStatus.ERROR, "root failed")

        (trace,) = _exported(client)
        assert trace["status"] == "error"
        assert trace["error_count"] == 2
        # The root span's message is preferred
        assert trace["status_message"] == "root failed"

    def test_status_message_falls_back_to_first_error_span(self, client):
        with client.create_contextual_trace("t"):
            with client.create_contextual_span("root"):
                with pytest.raises(ValueError):
                    with client.create_contextual_span("failing_child"):
                        raise ValueError("tool exploded")

        (trace,) = _exported(client)
        assert trace["status"] == "error"
        assert trace["status_message"] == "tool exploded"
        assert trace["error_count"] == 1

    def test_clean_trace_stays_ok(self, client):
        with client.create_contextual_trace("t"):
            with client.create_contextual_span("a"):
                pass
            with trace_operation("b"):
                pass

        (trace,) = _exported(client)
        assert trace["status"] == "ok"
        assert trace["status_message"] is None
        assert trace["error_count"] == 0

    def test_explicit_trace_status_is_not_overridden(self, client):
        with client.create_contextual_trace("t") as t:
            t.set_status(SpanStatus.OK, "partial success is fine")
            with trace_operation("op") as span:
                span.set_status(SpanStatus.ERROR, "handled failure")

        (trace,) = _exported(client)
        assert trace["status"] == "ok"
        assert trace["status_message"] == "partial success is fine"
        # error_count still reflects the failed span
        assert trace["error_count"] == 1

    def test_error_count_not_double_counted_via_trace_finish_span(self):
        trace = Trace("t")
        span = trace.create_span("s")
        span.set_status(SpanStatus.ERROR, "bad")
        trace.finish_span(span.span_id)
        trace.finish()

        assert trace.error_count == 1
        assert trace.status == SpanStatus.ERROR
        assert trace.status_message == "bad"

    def test_existing_higher_error_count_is_kept(self):
        """Integrations that count failures themselves are not lowered."""
        trace = Trace("t")
        trace.error_count = 3
        trace.finish()

        assert trace.error_count == 3
        assert trace.status == SpanStatus.ERROR
