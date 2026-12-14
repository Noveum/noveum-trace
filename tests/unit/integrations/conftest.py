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


_PLUGIN_SOURCES = {
    "1.5.2": (
        "def create_tools_config(tool_ctx, *, _only_single_type=False): ...\n",
        "def _is_gemini_3_model(model):\n    return 'gemini-3' in model.lower()\n",
    ),
    "1.6.6": (
        "def create_tools_config(tool_ctx, *, allow_mixed_tools=True): ...\n",
        "def _is_gemini_3_model(model):\n    return 'gemini-3' in model.lower()\n",
    ),
    "1.8.9": (
        "def create_tools_config(tool_ctx, *, allow_mixed_tools=True): ...\n",
        "def _is_gemini_3_model(model):\n    return 'gemini-3' in model.lower()\n"
        "def _is_gemini_3_or_newer(model):\n"
        "    return 'gemini-3' in model.lower() or 'gemini-4' in model.lower()\n",
    ),
}


@pytest.fixture
def gemini_plugin(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Stand in livekit-plugins-google's tool-mixing code as a given version has it."""

    def install(version: str) -> None:
        utils_source, llm_source = _PLUGIN_SOURCES[version]
        for name, source in (("utils", utils_source), ("llm", llm_source)):
            module = types.ModuleType(f"livekit.plugins.google.{name}")
            exec(source, module.__dict__)
            monkeypatch.setitem(sys.modules, module.__name__, module)

    return install
