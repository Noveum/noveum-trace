"""Session ID and system prompt on traces of real LangGraph graphs (fake model)."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

import pytest

pytest.importorskip("langgraph")

from langchain_core.language_models.fake_chat_models import (  # noqa: E402
    FakeListChatModel,
)
from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402
from langchain_core.runnables import RunnableConfig  # noqa: E402
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from langgraph.graph import START, MessagesState, StateGraph  # noqa: E402

import noveum_trace  # noqa: E402
from noveum_trace.integrations.langchain import (  # noqa: E402
    NoveumTraceCallbackHandler,
)

SYSTEM_PROMPT = "You are a careful assistant."


class FakeModel(FakeListChatModel):
    responses: list[str] = ["ok"]

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeModel":
        return self


def exported(client: Any) -> list[dict[str, Any]]:
    return [
        call.args[0].to_dict() for call in client.transport.export_trace.call_args_list
    ]


def session_ids(client: Any) -> list[Optional[str]]:
    return [trace["metadata"]["session_id"] for trace in exported(client)]


def llm_spans(trace: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        span["attributes"]
        for span in trace["spans"]
        if "llm.model" in span["attributes"]
    ]


def only_llm_span(client: Any) -> dict[str, Any]:
    (trace,) = exported(client)
    (span,) = llm_spans(trace)
    return span


def build_graph(
    *system_messages: SystemMessage, checkpointer: Any = None, wait: Any = None
) -> Any:
    model = FakeModel()
    prefix = system_messages or (SystemMessage(SYSTEM_PROMPT),)

    def agent(state: MessagesState, config: RunnableConfig) -> dict[str, Any]:
        if wait:
            wait()
        return {"messages": [model.invoke([*prefix, *state["messages"]], config)]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_edge(START, "agent")
    return graph.compile(checkpointer=checkpointer)


def build_async_graph(wait: Any = None) -> Any:
    model = FakeModel()

    async def agent(state: MessagesState, config: RunnableConfig) -> dict[str, Any]:
        if wait:
            await wait()
        messages = [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
        return {"messages": [await model.ainvoke(messages, config)]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_edge(START, "agent")
    return graph.compile()


def ask(text: str = "hello") -> dict[str, Any]:
    return {"messages": [HumanMessage(text)]}


def run_config(thread_id: Any = None, **config: Any) -> dict[str, Any]:
    if thread_id is not None:
        config["configurable"] = {"thread_id": thread_id}
    return {"callbacks": [NoveumTraceCallbackHandler()], **config}


def assert_each_session_has_its_own_messages(client: Any) -> None:
    traces = exported(client)
    assert sorted(t["metadata"]["session_id"] for t in traces) == [
        "thread-a",
        "thread-b",
    ]
    for trace in traces:
        (span,) = llm_spans(trace)
        own = trace["metadata"]["session_id"]
        other = {"thread-a": "thread-b", "thread-b": "thread-a"}[own]
        assert f"from {own}" in span["llm.input.messages"]
        assert f"from {other}" not in span["llm.input.messages"]


class TestSessionId:
    def test_invoke(self, client_with_mocked_transport):
        graph = build_graph(checkpointer=MemorySaver())
        graph.invoke(ask(), run_config("thread-1"))
        graph.invoke(ask(), run_config("thread-1"))
        assert session_ids(client_with_mocked_transport) == ["thread-1", "thread-1"]

    def test_stream(self, client_with_mocked_transport):
        list(build_graph().stream(ask(), run_config("thread-1")))
        assert session_ids(client_with_mocked_transport) == ["thread-1"]

    async def test_ainvoke(self, client_with_mocked_transport):
        await build_async_graph().ainvoke(ask(), run_config("thread-1"))
        assert session_ids(client_with_mocked_transport) == ["thread-1"]

    async def test_astream(self, client_with_mocked_transport):
        async for _ in build_async_graph().astream(ask(), run_config("thread-1")):
            pass
        assert session_ids(client_with_mocked_transport) == ["thread-1"]

    def test_integer_thread_id_is_sent_as_text(self, client_with_mocked_transport):
        build_graph().invoke(ask(), run_config(42))
        assert session_ids(client_with_mocked_transport) == ["42"]

    def test_metadata_session_id_wins_over_thread_id(
        self, client_with_mocked_transport
    ):
        config = run_config("thread-1", metadata={"session_id": "session-1"})
        build_graph().invoke(ask(), config)
        assert session_ids(client_with_mocked_transport) == ["session-1"]

    def test_trace_context_session_id_wins_over_thread_id(
        self, client_with_mocked_transport
    ):
        with noveum_trace.trace_context(session_id="explicit"):
            build_graph().invoke(ask(), run_config("thread-1"))
        assert session_ids(client_with_mocked_transport) == ["explicit"]

    def test_run_without_thread_id_does_not_inherit_the_previous_one(
        self, client_with_mocked_transport
    ):
        graph, handler = build_graph(), NoveumTraceCallbackHandler()
        graph.invoke(ask(), {**run_config("thread-1"), "callbacks": [handler]})
        graph.invoke(ask(), {"callbacks": [handler]})
        assert session_ids(client_with_mocked_transport) == ["thread-1", None]

    def test_graph_inside_a_user_trace(self, client_with_mocked_transport):
        with noveum_trace.trace_operation("request"):
            build_graph().invoke(ask(), run_config("thread-1"))
        assert session_ids(client_with_mocked_transport) == ["thread-1"]

    def test_nested_subgraph(self, client_with_mocked_transport):
        parent = StateGraph(MessagesState)
        parent.add_node("child", build_graph())
        parent.add_edge(START, "child")
        graph = parent.compile(checkpointer=MemorySaver())
        graph.invoke(ask(), run_config("thread-1"))

        assert session_ids(client_with_mocked_transport) == ["thread-1"]
        span = only_llm_span(client_with_mocked_transport)
        assert span["llm.system_prompt"] == SYSTEM_PROMPT

    def test_parallel_os_threads_keep_their_own_session(
        self, client_with_mocked_transport
    ):
        both_running = threading.Barrier(2, timeout=30)
        graph = build_graph(wait=both_running.wait)

        def run(thread_id: str) -> None:
            graph.invoke(ask(f"from {thread_id}"), run_config(thread_id))

        with ThreadPoolExecutor(2) as pool:
            list(pool.map(run, ["thread-a", "thread-b"]))
        assert_each_session_has_its_own_messages(client_with_mocked_transport)

    async def test_parallel_async_runs_keep_their_own_session(
        self, client_with_mocked_transport
    ):
        arrived: list[int] = []

        async def both_running() -> None:
            arrived.append(1)
            while len(arrived) < 2:
                await asyncio.sleep(0.01)

        graph = build_async_graph(wait=both_running)
        # A context created before the tasks start is shared by both of them.
        assert noveum_trace.get_current_trace() is None
        await asyncio.wait_for(
            asyncio.gather(
                *(
                    graph.ainvoke(ask(f"from {thread_id}"), run_config(thread_id))
                    for thread_id in ("thread-a", "thread-b")
                )
            ),
            timeout=30,
        )
        assert_each_session_has_its_own_messages(client_with_mocked_transport)


class TestSystemPrompt:
    def test_system_message(self, client_with_mocked_transport):
        build_graph().invoke(ask(), run_config())
        span = only_llm_span(client_with_mocked_transport)
        assert span["llm.system_prompt"] == SYSTEM_PROMPT

    def test_several_system_messages_are_joined_in_order(
        self, client_with_mocked_transport
    ):
        blocks = [{"type": "text", "text": "Second."}]
        graph = build_graph(SystemMessage("First."), SystemMessage(blocks))
        graph.invoke(ask(), run_config())
        span = only_llm_span(client_with_mocked_transport)
        assert span["llm.system_prompt"] == "First.\n\nSecond."

    @pytest.mark.filterwarnings("ignore")
    @pytest.mark.parametrize(
        "prompt",
        [
            SYSTEM_PROMPT,
            SystemMessage(SYSTEM_PROMPT),
            lambda state: [SystemMessage(SYSTEM_PROMPT), *state["messages"]],
        ],
        ids=["text", "system-message", "callable"],
    )
    def test_create_react_agent_prompt(self, client_with_mocked_transport, prompt):
        prebuilt = pytest.importorskip("langgraph.prebuilt")
        agent = prebuilt.create_react_agent(FakeModel(), [], prompt=prompt)
        agent.invoke(ask(), run_config("thread-1"))
        span = only_llm_span(client_with_mocked_transport)
        assert span["llm.system_prompt"] == SYSTEM_PROMPT

    def test_create_agent_system_prompt(self, client_with_mocked_transport):
        agents = pytest.importorskip("langchain.agents")
        agent = agents.create_agent(FakeModel(), [], system_prompt=SYSTEM_PROMPT)
        agent.invoke(ask(), run_config("thread-1"))
        assert session_ids(client_with_mocked_transport) == ["thread-1"]
        span = only_llm_span(client_with_mocked_transport)
        assert span["llm.system_prompt"] == SYSTEM_PROMPT
