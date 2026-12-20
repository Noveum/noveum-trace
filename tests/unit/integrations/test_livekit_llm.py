"""Unit tests for LiveKit LLM wrapper."""

import asyncio
from unittest.mock import AsyncMock, Mock, patch

import pytest

from noveum_trace.integrations.livekit.livekit_llm import (
    LIVEKIT_AVAILABLE,
    LiveKitLLMWrapper,
    _WrappedLLMStream,
)
from noveum_trace.integrations.livekit.livekit_utils import (
    gemini_builtin_tools_sent,
    llm_reasoning_tokens,
)
from noveum_trace.utils.llm_utils import estimate_cost


class AsyncStreamMock:
    """Mock async stream that wraps an async generator and adds aclose."""

    def __init__(self, generator):
        self._generator = generator
        self._aclose = AsyncMock()

    def __anext__(self):
        return self._generator.__anext__()

    async def aclose(self):
        await self._aclose()


@pytest.fixture
def mock_base_llm():
    """Create a mock base LLM."""
    llm = Mock()
    llm.model = "gpt-4"
    llm.provider = "openai"
    llm.label = "openai.LLM"
    llm.on = Mock()
    llm.off = Mock()
    llm.prewarm = Mock()
    llm.aclose = AsyncMock()
    return llm


@pytest.fixture
def mock_chat_context():
    """Create a mock chat context."""
    if not LIVEKIT_AVAILABLE:
        pytest.skip("LiveKit not available")

    from livekit.agents.llm import ChatContext

    ctx = ChatContext()
    ctx.add_message(role="system", content="You are a helpful assistant.")
    ctx.add_message(role="user", content="Hello, how are you?")
    return ctx


@pytest.fixture
def mock_tools():
    """Create mock tools."""
    tool1 = Mock()
    tool1.name = "get_weather"
    tool1.description = "Get weather information"
    tool1.args_schema = {
        "type": "object",
        "properties": {"location": {"type": "string"}},
    }

    tool2 = Mock()
    tool2.name = "calculate"
    tool2.description = "Perform calculations"
    tool2.args_schema = {
        "type": "object",
        "properties": {"expression": {"type": "string"}},
    }

    return [tool1, tool2]


class TestLiveKitLLMWrapper:
    """Test LiveKitLLMWrapper class."""

    def test_initialization(self, mock_base_llm):
        """Test wrapper initialization."""
        wrapper = LiveKitLLMWrapper(
            llm=mock_base_llm,
            session_id="test_session",
            job_context={"job_id": "test_job"},
        )

        assert wrapper._base_llm == mock_base_llm
        assert wrapper._session_id == "test_session"
        assert wrapper._job_context == {"job_id": "test_job"}

        # Check event forwarding was set up
        if LIVEKIT_AVAILABLE:
            assert mock_base_llm.on.call_count == 2

    def test_initialization_without_job_context(self, mock_base_llm):
        """Test wrapper initialization without job context."""
        wrapper = LiveKitLLMWrapper(
            llm=mock_base_llm,
            session_id="test_session",
        )

        assert wrapper._job_context == {}

    @patch("noveum_trace.integrations.livekit.livekit_llm.LIVEKIT_AVAILABLE", True)
    def test_model_property(self, mock_base_llm):
        """Test model property delegation."""
        wrapper = LiveKitLLMWrapper(
            llm=mock_base_llm,
            session_id="test_session",
        )

        assert wrapper.model == "gpt-4"

    @patch("noveum_trace.integrations.livekit.livekit_llm.LIVEKIT_AVAILABLE", True)
    def test_provider_property(self, mock_base_llm):
        """Test provider property delegation."""
        wrapper = LiveKitLLMWrapper(
            llm=mock_base_llm,
            session_id="test_session",
        )

        assert wrapper.provider == "openai"

    @patch("noveum_trace.integrations.livekit.livekit_llm.LIVEKIT_AVAILABLE", True)
    def test_label_property(self, mock_base_llm):
        """Test label property delegation."""
        wrapper = LiveKitLLMWrapper(
            llm=mock_base_llm,
            session_id="test_session",
        )

        assert wrapper.label == "openai.LLM"

    def test_prewarm(self, mock_base_llm):
        """Test prewarm delegation."""
        wrapper = LiveKitLLMWrapper(
            llm=mock_base_llm,
            session_id="test_session",
        )

        wrapper.prewarm()
        mock_base_llm.prewarm.assert_called_once()

    @pytest.mark.asyncio
    async def test_aclose(self, mock_base_llm):
        """Test aclose with event handler cleanup."""
        wrapper = LiveKitLLMWrapper(
            llm=mock_base_llm,
            session_id="test_session",
        )

        await wrapper.aclose()

        if LIVEKIT_AVAILABLE:
            # Check event handlers were unregistered
            assert mock_base_llm.off.call_count >= 2
        mock_base_llm.aclose.assert_called_once()

    def test_chat_returns_wrapped_stream(self, mock_base_llm, mock_chat_context):
        """Test that chat() returns a wrapped stream."""
        if not LIVEKIT_AVAILABLE:
            pytest.skip("LiveKit not available")

        mock_stream = Mock()
        mock_base_llm.chat = Mock(return_value=mock_stream)

        wrapper = LiveKitLLMWrapper(
            llm=mock_base_llm,
            session_id="test_session",
        )

        result = wrapper.chat(chat_ctx=mock_chat_context, tools=[])

        assert isinstance(result, _WrappedLLMStream)
        assert result._base_stream == mock_stream
        mock_base_llm.chat.assert_called_once()


class TestWrappedLLMStream:
    """Test _WrappedLLMStream class."""

    @pytest.fixture
    def mock_wrapper(self, mock_base_llm):
        """Create a mock wrapper."""
        wrapper = LiveKitLLMWrapper(
            llm=mock_base_llm,
            session_id="test_session",
            job_context={"job_id": "test_job"},
        )
        return wrapper

    @pytest.fixture
    def create_mock_chunk(self):
        """Factory for creating mock ChatChunk objects."""
        if not LIVEKIT_AVAILABLE:
            pytest.skip("LiveKit not available")

        from livekit.agents.llm import ChatChunk, ChoiceDelta

        def _create(
            content=None,
            role=None,
            tool_calls=None,
            usage=None,
            chunk_id="test_chunk_id",
        ):
            delta = None
            if content or role or tool_calls:
                delta = ChoiceDelta(
                    content=content,
                    role=role,
                    tool_calls=tool_calls or [],
                )

            return ChatChunk(
                id=chunk_id,
                delta=delta,
                usage=usage,
            )

        return _create

    @pytest.mark.asyncio
    async def test_chunk_buffering(
        self, mock_wrapper, mock_chat_context, create_mock_chunk
    ):
        """Test that chunks are buffered correctly."""
        if not LIVEKIT_AVAILABLE:
            pytest.skip("LiveKit not available")

        # Create mock base stream that yields chunks
        chunks = [
            create_mock_chunk(content="Hello"),
            create_mock_chunk(content=" world"),
            create_mock_chunk(content="!"),
        ]

        async def chunk_generator():
            for chunk in chunks:
                yield chunk

        mock_base_stream = AsyncStreamMock(chunk_generator())

        wrapped_stream = _WrappedLLMStream(
            base_stream=mock_base_stream,
            llm_wrapper=mock_wrapper,
            chat_ctx=mock_chat_context,
            tools=[],
            kwargs={},
        )

        # Consume stream
        collected = []
        with patch("noveum_trace.integrations.livekit.livekit_llm.get_current_trace"):
            try:
                async for chunk in wrapped_stream:
                    collected.append(chunk)
            except StopAsyncIteration:
                pass

        # Check buffering
        assert len(wrapped_stream._buffered_chunks) == 3
        assert wrapped_stream._response_content == "Hello world!"

    @pytest.mark.asyncio
    async def test_ttft_measurement(
        self, mock_wrapper, mock_chat_context, create_mock_chunk
    ):
        """Test time to first token measurement."""
        if not LIVEKIT_AVAILABLE:
            pytest.skip("LiveKit not available")

        # First chunk has content (starts TTFT)
        chunks = [
            create_mock_chunk(content="Hello"),
            create_mock_chunk(content=" world"),
        ]

        async def chunk_generator():
            await asyncio.sleep(0.1)  # Simulate delay
            for chunk in chunks:
                yield chunk

        mock_base_stream = AsyncStreamMock(chunk_generator())

        wrapped_stream = _WrappedLLMStream(
            base_stream=mock_base_stream,
            llm_wrapper=mock_wrapper,
            chat_ctx=mock_chat_context,
            tools=[],
            kwargs={},
        )

        # Consume first chunk
        with patch("noveum_trace.integrations.livekit.livekit_llm.get_current_trace"):
            try:
                await wrapped_stream.__anext__()
                assert wrapped_stream._ttft is not None
                assert wrapped_stream._ttft > 0
            except StopAsyncIteration:
                pass

    @pytest.mark.asyncio
    async def test_usage_capture(
        self, mock_wrapper, mock_chat_context, create_mock_chunk
    ):
        """Test that usage information is captured."""
        if not LIVEKIT_AVAILABLE:
            pytest.skip("LiveKit not available")

        from livekit.agents.llm import CompletionUsage

        usage = CompletionUsage(
            completion_tokens=10,
            prompt_tokens=20,
            prompt_cached_tokens=5,
            total_tokens=30,
        )

        chunks = [
            create_mock_chunk(content="Hello"),
            create_mock_chunk(content=" world", usage=usage),
        ]

        async def chunk_generator():
            for chunk in chunks:
                yield chunk

        mock_base_stream = AsyncStreamMock(chunk_generator())

        wrapped_stream = _WrappedLLMStream(
            base_stream=mock_base_stream,
            llm_wrapper=mock_wrapper,
            chat_ctx=mock_chat_context,
            tools=[],
            kwargs={},
        )

        # Consume stream
        with patch("noveum_trace.integrations.livekit.livekit_llm.get_current_trace"):
            try:
                async for _ in wrapped_stream:
                    pass
            except StopAsyncIteration:
                pass

        # Check usage was captured
        assert wrapped_stream._usage == usage
        assert wrapped_stream._usage.completion_tokens == 10
        assert wrapped_stream._usage.prompt_tokens == 20

    @pytest.mark.asyncio
    async def test_tool_calls_capture(
        self, mock_wrapper, mock_chat_context, create_mock_chunk
    ):
        """Test that tool calls are captured."""
        if not LIVEKIT_AVAILABLE:
            pytest.skip("LiveKit not available")

        from livekit.agents.llm import FunctionToolCall

        tool_call = FunctionToolCall(
            type="function",
            name="get_weather",
            arguments='{"location": "Paris"}',
            call_id="call_123",
        )

        chunks = [
            create_mock_chunk(content="Let me check"),
            create_mock_chunk(tool_calls=[tool_call]),
        ]

        async def chunk_generator():
            for chunk in chunks:
                yield chunk

        mock_base_stream = AsyncStreamMock(chunk_generator())

        wrapped_stream = _WrappedLLMStream(
            base_stream=mock_base_stream,
            llm_wrapper=mock_wrapper,
            chat_ctx=mock_chat_context,
            tools=[],
            kwargs={},
        )

        # Consume stream
        with patch("noveum_trace.integrations.livekit.livekit_llm.get_current_trace"):
            try:
                async for _ in wrapped_stream:
                    pass
            except StopAsyncIteration:
                pass

        # Check tool calls were captured
        assert len(wrapped_stream._tool_calls) == 1
        assert wrapped_stream._tool_calls[0].name == "get_weather"

    @pytest.mark.asyncio
    async def test_span_creation_on_stream_end(
        self, mock_wrapper, mock_chat_context, create_mock_chunk
    ):
        """Test that span is created when stream ends."""
        if not LIVEKIT_AVAILABLE:
            pytest.skip("LiveKit not available")

        chunks = [create_mock_chunk(content="Test")]

        async def chunk_generator():
            for chunk in chunks:
                yield chunk

        mock_base_stream = AsyncStreamMock(chunk_generator())

        wrapped_stream = _WrappedLLMStream(
            base_stream=mock_base_stream,
            llm_wrapper=mock_wrapper,
            chat_ctx=mock_chat_context,
            tools=[],
            kwargs={},
        )

        # Mock trace and client
        mock_trace = Mock()
        mock_client = Mock()
        mock_span = Mock()
        mock_client.start_span = Mock(return_value=mock_span)
        mock_client.finish_span = Mock()

        with patch(
            "noveum_trace.integrations.livekit.livekit_llm.get_current_trace",
            return_value=mock_trace,
        ):
            with patch(
                "noveum_trace.get_client",
                return_value=mock_client,
            ):
                # Consume stream
                try:
                    async for _ in wrapped_stream:
                        pass
                except StopAsyncIteration:
                    pass

        # Verify span was created and finished
        assert mock_client.start_span.called
        assert mock_client.finish_span.called
        assert wrapped_stream._span_created

    @pytest.mark.asyncio
    async def test_error_handling(
        self, mock_wrapper, mock_chat_context, create_mock_chunk
    ):
        """Test error handling during streaming."""
        if not LIVEKIT_AVAILABLE:
            pytest.skip("LiveKit not available")

        chunks = [create_mock_chunk(content="Test")]

        async def chunk_generator():
            for chunk in chunks:
                yield chunk
            raise RuntimeError("Test error")

        mock_base_stream = AsyncStreamMock(chunk_generator())

        wrapped_stream = _WrappedLLMStream(
            base_stream=mock_base_stream,
            llm_wrapper=mock_wrapper,
            chat_ctx=mock_chat_context,
            tools=[],
            kwargs={},
        )

        # Mock trace and client
        mock_trace = Mock()
        mock_client = Mock()
        mock_span = Mock()
        mock_client.start_span = Mock(return_value=mock_span)
        mock_client.finish_span = Mock()

        with patch(
            "noveum_trace.integrations.livekit.livekit_llm.get_current_trace",
            return_value=mock_trace,
        ):
            with patch(
                "noveum_trace.get_client",
                return_value=mock_client,
            ):
                # Consume stream - should raise error
                with pytest.raises(RuntimeError, match="Test error"):
                    async for _ in wrapped_stream:
                        pass

        # Error flag should be set
        assert wrapped_stream._had_error

    @pytest.mark.asyncio
    async def test_aclose_creates_span_if_not_created(
        self, mock_wrapper, mock_chat_context
    ):
        """Test that aclose creates span if not already created."""
        if not LIVEKIT_AVAILABLE:
            pytest.skip("LiveKit not available")

        # Create empty async generator
        async def empty_generator():
            return
            yield  # Make it a generator

        mock_base_stream = AsyncStreamMock(empty_generator())

        wrapped_stream = _WrappedLLMStream(
            base_stream=mock_base_stream,
            llm_wrapper=mock_wrapper,
            chat_ctx=mock_chat_context,
            tools=[],
            kwargs={},
        )

        # Mock trace and client
        mock_trace = Mock()
        mock_client = Mock()
        mock_span = Mock()
        mock_client.start_span = Mock(return_value=mock_span)
        mock_client.finish_span = Mock()

        with patch(
            "noveum_trace.integrations.livekit.livekit_llm.get_current_trace",
            return_value=mock_trace,
        ):
            with patch(
                "noveum_trace.get_client",
                return_value=mock_client,
            ):
                await wrapped_stream.aclose()

        # Span should be created
        assert wrapped_stream._span_created
        assert mock_client.start_span.called


class TestTokenMetrics:
    """Test _add_token_metrics, including derived reasoning tokens."""

    @pytest.fixture
    def wrapped_stream(self, mock_base_llm, mock_chat_context):
        """Create a wrapped stream with no usage set."""
        wrapper = LiveKitLLMWrapper(
            llm=mock_base_llm,
            session_id="test_session",
            job_context={"job_id": "test_job"},
        )
        return _WrappedLLMStream(
            base_stream=AsyncStreamMock(iter(())),
            llm_wrapper=wrapper,
            chat_ctx=mock_chat_context,
            tools=[],
            kwargs={},
        )

    def test_reasoning_tokens_derived_from_total(self, wrapped_stream):
        """Gemini-style usage: thoughts are only visible inside total_tokens."""
        if not LIVEKIT_AVAILABLE:
            pytest.skip("LiveKit not available")
        from livekit.agents.llm import CompletionUsage

        wrapped_stream._usage = CompletionUsage(
            completion_tokens=18, prompt_tokens=18, total_tokens=162
        )
        attributes = {"llm.provider": "Google", "llm.model": "gemini-3.8-flash"}
        wrapped_stream._add_token_metrics(attributes)

        assert attributes["llm.prompt_tokens"] == 18
        assert attributes["llm.completion_tokens"] == 18
        assert attributes["llm.total_tokens"] == 162
        assert attributes["llm.reasoning_tokens"] == 126

    def test_gemini_reasoning_zero_when_total_matches(self, wrapped_stream):
        """Gemini with thinking off: total equals prompt plus completion."""
        wrapped_stream._usage = Mock(
            completion_tokens=10, prompt_tokens=20, total_tokens=30, spec=[]
        )
        attributes = {"llm.model": "gemini-3.1-flash-lite"}
        wrapped_stream._add_token_metrics(attributes)

        assert attributes["llm.reasoning_tokens"] == 0

    def test_gemini_missing_total_reports_no_reasoning(self, wrapped_stream):
        """The Gemini plugin reports a missing total as 0: reasoning is unknown."""
        wrapped_stream._usage = Mock(
            completion_tokens=10, prompt_tokens=20, total_tokens=0, spec=[]
        )
        attributes = {"llm.model": "gemini-3.1-flash-lite"}
        wrapped_stream._add_token_metrics(attributes)

        assert "llm.reasoning_tokens" not in attributes

    def test_reasoning_is_computed_once_per_span(self, wrapped_stream):
        """Token attributes and cost read the same reasoning result."""
        wrapped_stream._usage = Mock(
            completion_tokens=18, prompt_tokens=18, total_tokens=162, spec=[]
        )
        attributes = {"llm.model": "gemini-3.8-flash"}
        with patch(
            "noveum_trace.integrations.livekit.livekit_llm.llm_reasoning_tokens",
            wraps=llm_reasoning_tokens,
        ) as helper:
            wrapped_stream._add_token_metrics(attributes)
            wrapped_stream._add_cost_metrics(attributes)
        assert helper.call_count == 1
        assert attributes["llm.reasoning_tokens"] == 126

    def test_reasoning_tokens_never_negative(self, wrapped_stream):
        """A total below prompt plus completion clamps to 0."""
        wrapped_stream._usage = Mock(
            completion_tokens=10, prompt_tokens=20, total_tokens=25, spec=[]
        )
        attributes = {"llm.provider": "google"}
        wrapped_stream._add_token_metrics(attributes)

        assert attributes["llm.reasoning_tokens"] == 0

    def test_no_derived_reasoning_for_other_providers(self, wrapped_stream):
        """A non-Gemini total can hold cache or tool tokens, so nothing is derived."""
        wrapped_stream._usage = Mock(
            completion_tokens=120, prompt_tokens=4, total_tokens=1224, spec=[]
        )
        attributes = {"llm.provider": "aws", "llm.model": "claude-sonnet"}
        wrapped_stream._add_token_metrics(attributes)

        assert "llm.reasoning_tokens" not in attributes

    @pytest.mark.parametrize(
        "tools, reasoning, output_tokens",
        [
            pytest.param(
                lambda t: [t.url_context()], None, 300, id="built-in tool sent"
            ),
            pytest.param(
                lambda t: [t.end_call, t.url_context()],
                10000,
                10300,
                id="plugin drops built-in tool beside a function tool",
            ),
        ],
    )
    def test_reasoning_follows_the_tools_gemini_receives(
        self, wrapped_stream, gemini_tools, tools, reasoning, output_tokens
    ):
        """Built-in tool results are in Gemini's total too, when the tool is sent."""
        from livekit.agents.llm import CompletionUsage

        wrapped_stream._tools = tools(gemini_tools)
        wrapped_stream._usage = CompletionUsage(
            completion_tokens=300, prompt_tokens=500, total_tokens=10800
        )
        attributes = {"llm.provider": "Gemini", "llm.model": "gemini-2.0-flash"}
        wrapped_stream._add_token_metrics(attributes)
        wrapped_stream._add_cost_metrics(attributes)

        assert attributes.get("llm.reasoning_tokens") == reasoning
        expected = estimate_cost(
            "gemini-2.0-flash", input_tokens=500, output_tokens=output_tokens
        )
        assert attributes["llm.cost.output"] == expected["output_cost"]

    @pytest.mark.parametrize(
        "provider, reasoning", [("Gemini", None), ("Vertex AI", 10000)]
    )
    def test_span_passes_its_model_and_provider_to_the_tool_check(
        self, wrapped_stream, gemini_tools, gemini_plugin, provider, reasoning
    ):
        """Gemini 3 on the Gemini API gets both kinds of tool; Vertex AI drops built-ins."""
        from livekit.agents.llm import CompletionUsage

        gemini_plugin("1.8.9")
        wrapped_stream._tools = [gemini_tools.end_call, gemini_tools.url_context()]
        wrapped_stream._usage = CompletionUsage(
            completion_tokens=300, prompt_tokens=500, total_tokens=10800
        )
        attributes = {"llm.provider": provider, "llm.model": "gemini-3-flash"}
        wrapped_stream._add_token_metrics(attributes)

        assert attributes.get("llm.reasoning_tokens") == reasoning

    def test_no_reasoning_tokens_when_total_absent(self, wrapped_stream):
        """No reasoning attribute is written when total_tokens is missing."""
        wrapped_stream._usage = Mock(
            completion_tokens=18, prompt_tokens=18, total_tokens=None, spec=[]
        )
        attributes = {"llm.provider": "google"}
        wrapped_stream._add_token_metrics(attributes)

        assert attributes["llm.prompt_tokens"] == 18
        assert attributes["llm.completion_tokens"] == 18
        assert "llm.reasoning_tokens" not in attributes

    def test_no_derived_reasoning_when_prompt_missing(self, wrapped_stream):
        """A missing prompt count is not read as zero."""
        wrapped_stream._usage = Mock(
            completion_tokens=40, prompt_tokens=None, total_tokens=4040, spec=[]
        )
        attributes = {"llm.provider": "google"}
        wrapped_stream._add_token_metrics(attributes)

        assert "llm.reasoning_tokens" not in attributes

    def test_non_numeric_counts_do_not_raise(self, wrapped_stream):
        """Malformed counts leave reasoning out instead of failing the span."""
        wrapped_stream._usage = Mock(
            completion_tokens="18", prompt_tokens="18", total_tokens="162", spec=[]
        )
        attributes = {"llm.provider": "google"}
        wrapped_stream._add_token_metrics(attributes)

        assert "llm.reasoning_tokens" not in attributes

    def test_native_reasoning_tokens_preferred(self, wrapped_stream):
        """Newer plugins: completion includes thoughts, reasoning_tokens carries them."""
        wrapped_stream._usage = Mock(
            completion_tokens=144,
            prompt_tokens=18,
            total_tokens=162,
            reasoning_tokens=126,
            spec=[],
        )
        attributes = {}
        wrapped_stream._add_token_metrics(attributes)

        assert attributes["llm.reasoning_tokens"] == 126

    def test_float_native_reasoning_accepted(self, wrapped_stream):
        """A native count that arrives as a float is still used."""
        wrapped_stream._usage = Mock(
            completion_tokens=144,
            prompt_tokens=18,
            total_tokens=162,
            reasoning_tokens=126.0,
            spec=[],
        )
        attributes = {"llm.provider": "google"}
        wrapped_stream._add_token_metrics(attributes)

        assert attributes["llm.reasoning_tokens"] == 126

    def test_zero_native_reasoning_falls_back_to_difference(self, wrapped_stream):
        """On Gemini, a reasoning_tokens field left at 0 does not hide thoughts."""
        wrapped_stream._usage = Mock(
            completion_tokens=18,
            prompt_tokens=18,
            total_tokens=162,
            reasoning_tokens=0,
            spec=[],
        )
        attributes = {"llm.provider": "google"}
        wrapped_stream._add_token_metrics(attributes)

        assert attributes["llm.reasoning_tokens"] == 126

    @pytest.mark.parametrize(
        ("provider", "usage", "expected_output"),
        [
            ("google", {"completion_tokens": 18, "total_tokens": 162}, 144),
            (
                "google",
                {
                    "completion_tokens": 144,
                    "total_tokens": 162,
                    "reasoning_tokens": 126,
                },
                144,
            ),
            (
                "google",
                {"completion_tokens": 18, "total_tokens": 162, "reasoning_tokens": 0},
                144,
            ),
            ("google", {"completion_tokens": 10, "total_tokens": 28}, 10),
            (
                "xai",
                {"completion_tokens": 9, "total_tokens": 121, "reasoning_tokens": 94},
                103,
            ),
            ("aws", {"completion_tokens": 120, "total_tokens": 1242}, 120),
        ],
    )
    def test_cost_estimate_bills_reasoning_once(
        self, wrapped_stream, provider, usage, expected_output
    ):
        """Reasoning outside completion is added to output for cost, once."""
        wrapped_stream._usage = Mock(spec=[], prompt_tokens=18, **usage)
        attributes = {"llm.provider": provider, "llm.model": "some-model"}

        with patch(
            "noveum_trace.utils.llm_utils.estimate_cost",
            return_value={"input_cost": 0, "output_cost": 0, "total_cost": 0},
        ) as estimate:
            wrapped_stream._add_cost_metrics(attributes)

        assert estimate.call_args.kwargs["output_tokens"] == expected_output
        assert estimate.call_args.kwargs["input_tokens"] == 18

    def test_no_token_attributes_without_usage(self, wrapped_stream):
        """Nothing is written when no usage was captured."""
        wrapped_stream._usage = None
        attributes = {}
        wrapped_stream._add_token_metrics(attributes)

        assert attributes == {}


class TestGeminiBuiltinToolsSent:
    """livekit-plugins-google sends built-in tools only without function tools."""

    @pytest.mark.parametrize(
        "tools, sent",
        [
            pytest.param(lambda t: [t.url_context()], True, id="built-in only"),
            pytest.param(
                lambda t: [t.toolset(t.url_context())], True, id="inside a toolset"
            ),
            pytest.param(
                lambda t: [t.toolset(t.toolset(t.url_context()))],
                True,
                id="inside a nested toolset",
            ),
            pytest.param(
                lambda t: [t.other_provider_tool(), t.url_context()],
                True,
                id="other provider's tool is ignored",
            ),
            pytest.param(
                lambda t: [t.end_call, t.url_context()], False, id="function tool"
            ),
            pytest.param(
                lambda t: [t.toolset(t.end_call), t.url_context()],
                False,
                id="function tool inside a toolset",
            ),
            pytest.param(
                lambda t: [t.other_provider_tool()], False, id="no Gemini tool"
            ),
            pytest.param(lambda t: [], False, id="no tools"),
            pytest.param(lambda t: None, False, id="not a list"),
        ],
    )
    def test_matches_the_plugin(self, gemini_tools, tools, sent):
        assert gemini_builtin_tools_sent(tools(gemini_tools)) is sent

    @pytest.mark.parametrize(
        "plugin, model, provider, sent",
        [
            pytest.param("1.8.9", "gemini-3-flash", "Gemini", True, id="Gemini 3"),
            pytest.param(
                "1.8.9", "Gemini-3-Pro", "Gemini", True, id="upper-case model name"
            ),
            pytest.param("1.8.9", "gemini-4-argon", "Gemini", True, id="Gemini 4"),
            pytest.param("1.8.9", "gemini-3-flash", "Vertex AI", False, id="Vertex AI"),
            pytest.param("1.8.9", "gemini-2.5-flash", "Gemini", False, id="2.5"),
            pytest.param(
                "1.6.6", "gemini-4-argon", "Gemini", False, id="1.6.6 Gemini 4"
            ),
            pytest.param("1.6.6", "gemini-3-flash", "Gemini", True, id="1.6.6"),
            pytest.param("1.5.2", "gemini-3-flash", "Gemini", False, id="before 1.6.6"),
        ],
    )
    def test_newer_plugins_send_both_kinds_to_newer_models(
        self, gemini_tools, gemini_plugin, plugin, model, provider, sent
    ):
        gemini_plugin(plugin)
        tools = [gemini_tools.end_call, gemini_tools.url_context()]

        assert gemini_builtin_tools_sent(tools, model=model, provider=provider) is sent

    def test_function_tools_alone_send_no_built_in_tool(
        self, gemini_tools, gemini_plugin
    ):
        gemini_plugin("1.8.9")

        assert (
            gemini_builtin_tools_sent(
                [gemini_tools.end_call], model="gemini-3-flash", provider="Gemini"
            )
            is False
        )

    def test_never_imports_the_google_plugin(self, monkeypatch):
        """Importing it registers a LiveKit plugin, which raises off the main thread."""
        import sys

        attempted = []

        class RecordImports:
            def find_spec(self, name, path=None, target=None):
                if name == "livekit.plugins" or name.startswith(
                    "livekit.plugins.google"
                ):
                    attempted.append(name)
                return None

        for name in [m for m in sys.modules if m.startswith("livekit.plugins.google")]:
            monkeypatch.delitem(sys.modules, name)
        monkeypatch.setattr(sys, "meta_path", [RecordImports(), *sys.meta_path])

        assert gemini_builtin_tools_sent([object()]) is False
        assert attempted == []

    def test_false_when_the_plugin_module_is_stubbed(self, gemini_tools, monkeypatch):
        import sys
        from unittest.mock import MagicMock

        monkeypatch.setitem(sys.modules, "livekit.plugins.google.tools", MagicMock())

        assert gemini_builtin_tools_sent([gemini_tools.url_context()]) is False

    def test_false_without_the_google_plugin(self, gemini_tools, monkeypatch):
        import sys

        monkeypatch.setitem(sys.modules, "livekit.plugins.google.tools", None)

        assert gemini_builtin_tools_sent([gemini_tools.url_context()]) is False
