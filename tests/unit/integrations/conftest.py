import importlib
import sys
import types
from types import SimpleNamespace
from typing import Any

import pytest


def _livekit_llm_module():
    try:
        return importlib.import_module("livekit.agents.llm")
    except ImportError:
        pass
    return pytest.importorskip("livekit.agents.llm")


@pytest.fixture
def gemini_tools(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Tools as LiveKit hands them to an LLM: Gemini built-in, other provider's, function, toolset."""
    llm = _livekit_llm_module()
    try:
        from livekit.plugins.google.tools import GeminiTool
    except ImportError:

        class GeminiTool(llm.ProviderTool):  # type: ignore[no-redef]
            pass

        module = types.ModuleType("livekit.plugins.google.tools")
        module.GeminiTool = GeminiTool  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "livekit.plugins.google.tools", module)

    class UrlContext(GeminiTool):  # type: ignore[misc, valid-type]
        def __init__(self) -> None:
            pass

        @property
        def id(self) -> str:
            return "gemini_url_context"

        def to_tool_config(self) -> None:
            return None

    class WebSearch(llm.ProviderTool):  # type: ignore[misc, name-defined]
        def __init__(self) -> None:
            pass

        @property
        def id(self) -> str:
            return "openai_web_search"

    @llm.function_tool
    async def end_call() -> None:
        """End the call."""

    class Tools(llm.Toolset):  # type: ignore[misc, name-defined]
        def __init__(self, *tools: Any) -> None:
            self._listed = list(tools)

        @property
        def tools(self) -> list[Any]:
            return self._listed

    return SimpleNamespace(
        url_context=UrlContext,
        other_provider_tool=WebSearch,
        end_call=end_call,
        toolset=Tools,
    )
