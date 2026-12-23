"""Session ID and system prompt on plain LangChain runs (no LangGraph needed)."""

import json
from typing import Any

import pytest

pytest.importorskip("langchain_core")

from langchain_core.language_models.fake_chat_models import (  # noqa: E402
    FakeListChatModel,
)
from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402
from langchain_core.runnables import RunnableLambda  # noqa: E402

from noveum_trace.core.config import Config, SecurityConfig  # noqa: E402
from noveum_trace.integrations.langchain import (  # noqa: E402
    NoveumTraceCallbackHandler,
)
from noveum_trace.transport.http_transport import HttpTransport  # noqa: E402


def exported(client: Any) -> list[Any]:
    return [call.args[0] for call in client.transport.export_trace.call_args_list]


@pytest.mark.parametrize("key", ["session_id", "thread_id", "conversation_id"])
def test_chain_metadata_sets_the_session(client_with_mocked_transport, key):
    chain = RunnableLambda(lambda text: text) | FakeListChatModel(responses=["ok"])
    config = {"callbacks": [NoveumTraceCallbackHandler()], "metadata": {key: "s-1"}}
    chain.invoke("hello", config)
    (trace,) = exported(client_with_mocked_transport)
    assert trace.metadata.session_id == "s-1"


def test_system_prompt_is_set_only_when_there_is_one(client_with_mocked_transport):
    model = FakeListChatModel(responses=["ok"])
    config = {"callbacks": [NoveumTraceCallbackHandler()]}
    model.invoke([SystemMessage("Be brief."), HumanMessage("hello")], config)
    model.invoke([HumanMessage("hello")], config)
    prompts = [
        trace.spans[0].attributes.get("llm.system_prompt")
        for trace in exported(client_with_mocked_transport)
    ]
    assert prompts == ["Be brief.", None]


def test_pii_redaction_covers_session_id_and_system_prompt(
    client_with_mocked_transport,
):
    email = "jane.doe@example.com"
    FakeListChatModel(responses=["ok"]).invoke(
        [SystemMessage(f"The user is {email}."), HumanMessage("hello")],
        {
            "callbacks": [NoveumTraceCallbackHandler()],
            "metadata": {"session_id": email},
        },
    )
    (trace,) = exported(client_with_mocked_transport)
    security = SecurityConfig(pii_enabled=True, pii_salt="test-salt-for-redaction")
    transport = HttpTransport(
        Config(api_key="test-key", project="test", security=security)
    )
    payload = transport._format_trace_for_export(trace)

    assert email not in json.dumps(payload, default=str)
    assert payload["metadata"]["session_id"].startswith("EMAIL_")
    system_prompt = payload["spans"][0]["attributes"]["llm.system_prompt"]
    assert system_prompt.startswith("The user is EMAIL_")
