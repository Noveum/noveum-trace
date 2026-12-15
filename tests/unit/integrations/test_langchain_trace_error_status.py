"""
Regression tests: a LangGraph run whose node raises must export a trace with
status "error" and an error_count matching its failed spans.

The first test drives NoveumTraceCallbackHandler with the exact callback
sequence LangGraph 1.x emits for a graph whose ToolNode re-raises a
ValueError, so it runs with only langchain-core installed. The second test
runs a real LangGraph graph and is skipped when langgraph is not installed.
"""

from typing import Any
from uuid import uuid4

import pytest

import noveum_trace

pytest.importorskip("langchain_core")

from noveum_trace.integrations.langchain.langchain import (  # noqa: E402
    NoveumTraceCallbackHandler,
)


@pytest.fixture
def client():
    noveum_trace.shutdown()  # init() is a no-op if a client is already set
    noveum_trace.init(api_key="test-key", project="langgraph-status-tests")
    client = noveum_trace.get_client()
    client.transport.export_trace.reset_mock()
    yield client
    noveum_trace.shutdown()


def _exported(client) -> list[dict[str, Any]]:
    return [c.args[0].to_dict() for c in client.transport.export_trace.call_args_list]


def _node_metadata(node: str, step: int) -> dict[str, Any]:
    return {
        "ls_integration": "langgraph",
        "langgraph_step": step,
        "langgraph_node": node,
        "langgraph_triggers": (f"branch:to:{node}",),
        "langgraph_path": ("__pregel_pull", node),
        "langgraph_checkpoint_ns": f"{node}:{uuid4()}",
    }


def _run_graph_callbacks(handler: NoveumTraceCallbackHandler, fail: bool) -> None:
    """Replay the callbacks of: START -> agent -> tools (ToolNode) -> END."""
    graph_id, agent_id, tools_id, tool_id = uuid4(), uuid4(), uuid4(), uuid4()
    error = ValueError("tool exploded")

    handler.on_chain_start(
        None,
        {"messages": []},
        run_id=graph_id,
        parent_run_id=None,
        tags=[],
        metadata={"ls_integration": "langgraph"},
        name="LangGraph",
    )
    handler.on_chain_start(
        None,
        {"messages": []},
        run_id=agent_id,
        parent_run_id=graph_id,
        tags=["graph:step:1"],
        metadata=_node_metadata("agent", 1),
        name="agent",
    )
    handler.on_chain_end(
        {"messages": ["tool call"]},
        run_id=agent_id,
        parent_run_id=graph_id,
        tags=["graph:step:1"],
    )
    handler.on_chain_start(
        None,
        {"messages": ["tool call"]},
        run_id=tools_id,
        parent_run_id=graph_id,
        tags=["graph:step:2"],
        metadata=_node_metadata("tools", 2),
        name="tools",
    )
    handler.on_tool_start(
        {"name": "boom", "description": "Always fails."},
        "{'x': '1'}",
        run_id=tool_id,
        parent_run_id=tools_id,
        tags=["seq:step:1"],
        metadata=_node_metadata("tools", 2),
        name="boom",
        inputs={"x": "1"},
    )
    if fail:
        handler.on_tool_error(error, run_id=tool_id, parent_run_id=tools_id)
        handler.on_chain_error(error, run_id=tools_id, parent_run_id=graph_id)
        handler.on_chain_error(error, run_id=graph_id, parent_run_id=None)
    else:
        handler.on_tool_end("ok", run_id=tool_id, parent_run_id=tools_id)
        handler.on_chain_end({"messages": []}, run_id=tools_id, parent_run_id=graph_id)
        handler.on_chain_end({"messages": []}, run_id=graph_id, parent_run_id=None)


def _assert_failed_trace(trace: dict[str, Any]) -> None:
    error_spans = [s for s in trace["spans"] if s["status"] == "error"]
    names = {s["name"] for s in error_spans}
    # The root (graph) span and the tools node span both failed
    assert {"chain_start.node", "graph.node.tools"} <= names
    assert trace["status"] == "error"
    assert trace["status_message"] == "tool exploded"
    assert trace["error_count"] == len(error_spans)


def test_raising_tool_node_marks_trace_as_error(client):
    _run_graph_callbacks(NoveumTraceCallbackHandler(), fail=True)

    (trace,) = _exported(client)
    _assert_failed_trace(trace)


def test_clean_graph_run_stays_ok(client):
    _run_graph_callbacks(NoveumTraceCallbackHandler(), fail=False)

    (trace,) = _exported(client)
    assert all(s["status"] == "ok" for s in trace["spans"])
    assert trace["status"] == "ok"
    assert trace["status_message"] is None
    assert trace["error_count"] == 0


def test_real_langgraph_raising_tool_node_marks_trace_as_error(client):
    pytest.importorskip("langgraph")
    from typing import Annotated, TypedDict

    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool
    from langgraph.graph import END, START, StateGraph
    from langgraph.graph.message import add_messages
    from langgraph.prebuilt import ToolNode

    @tool
    def boom(x: str) -> str:
        """Always fails."""
        raise ValueError("tool exploded")

    class State(TypedDict):
        messages: Annotated[list, add_messages]

    def agent(state: State) -> dict[str, Any]:
        call = {"name": "boom", "args": {"x": "1"}, "id": "call_1"}
        return {"messages": [AIMessage(content="", tool_calls=[call])]}

    graph = StateGraph(State)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode([boom], handle_tool_errors=False))
    graph.add_edge(START, "agent")
    graph.add_edge("agent", "tools")
    graph.add_edge("tools", END)

    with pytest.raises(ValueError, match="tool exploded"):
        graph.compile().invoke(
            {"messages": []}, config={"callbacks": [NoveumTraceCallbackHandler()]}
        )

    (trace,) = _exported(client)
    _assert_failed_trace(trace)
