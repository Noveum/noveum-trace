"""
Unit tests for LiveKit session tracing.

Tests the session tracing functionality in livekit_session.py:
- setup_livekit_tracing
- _LiveKitTracingManager
- Event serialization functions
- Event handlers
"""

import asyncio
from collections.abc import Generator
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import AsyncMock, Mock, PropertyMock, patch

import pytest

from noveum_trace.utils.llm_utils import estimate_cost

# Skip all tests if LiveKit is not available
try:
    from noveum_trace.integrations.livekit.livekit_session import (
        _job_room_name,
        _LiveKitTracingManager,
        setup_livekit_tracing,
    )
    from noveum_trace.integrations.livekit.livekit_utils import (
        _serialize_chat_items,
        _serialize_event_data,
        _serialize_value,
        create_event_span,
    )

    LIVEKIT_SESSION_AVAILABLE = True
except ImportError:
    LIVEKIT_SESSION_AVAILABLE = False


@pytest.fixture
def mock_session() -> Generator[Mock, None, None]:
    """Create a mock AgentSession."""
    session = Mock()
    session.start = AsyncMock(return_value=None)
    session.on = Mock()
    session.off = Mock()
    yield session


@pytest.fixture
def mock_trace() -> Generator[Mock, None, None]:
    """Create a mock trace."""
    trace = Mock()
    trace.trace_id = "test_trace_123"
    trace.span_id = "test_span_456"
    trace.create_span = Mock(return_value=Mock())
    yield trace


@pytest.fixture
def mock_client() -> Generator[Mock, None, None]:
    """Create a mock noveum client."""
    client = Mock()
    mock_span = Mock()
    mock_span.span_id = "test_span_789"
    mock_span.attributes = {}
    client.start_span = Mock(return_value=mock_span)
    client.finish_span = Mock()
    client.start_trace = Mock(return_value=Mock())
    client.finish_trace = Mock()
    yield client


@pytest.mark.skipif(
    not LIVEKIT_SESSION_AVAILABLE, reason="LiveKit session not available"
)
class TestSerializeEventData:
    """Test _serialize_event_data function."""

    def test_serialize_event_data_none(self) -> None:
        """Test serialization of None."""
        result = _serialize_event_data(None)
        assert result == {}

    def test_serialize_event_data_dict(self) -> None:
        """Test serialization of dictionary."""
        event = {"key1": "value1", "key2": 42, "key3": True}
        result = _serialize_event_data(event)

        assert result["key1"] == "value1"
        assert result["key2"] == 42
        assert result["key3"] is True

    def test_serialize_event_data_with_prefix(self) -> None:
        """Test serialization with prefix."""
        event = {"key": "value"}
        result = _serialize_event_data(event, prefix="event")

        assert result["event.key"] == "value"

    def test_serialize_event_data_dataclass(self) -> None:
        """Test serialization of dataclass."""

        @dataclass
        class TestEvent:
            field1: str
            field2: int

        event = TestEvent(field1="test", field2=123)
        result = _serialize_event_data(event)

        assert result["field1"] == "test"
        assert result["field2"] == 123

    def test_serialize_event_data_pydantic_v2(self) -> None:
        """Test serialization of Pydantic v2 model."""
        event = Mock()
        event.model_dump = Mock(return_value={"key": "value"})

        result = _serialize_event_data(event)

        assert result["key"] == "value"
        event.model_dump.assert_called_once()

    def test_serialize_event_data_pydantic_v1(self) -> None:
        """Test serialization of Pydantic v1 model."""
        event = Mock()
        del event.model_dump  # Remove v2 method
        event.dict = Mock(return_value={"key": "value"})

        result = _serialize_event_data(event)

        assert result["key"] == "value"
        event.dict.assert_called_once()

    def test_serialize_event_data_nested_dict(self) -> None:
        """Test serialization of nested dictionary."""
        event = {"outer": {"inner": "value"}}
        result = _serialize_event_data(event)

        assert "outer.inner" in result
        assert result["outer.inner"] == "value"

    def test_serialize_event_data_list(self) -> None:
        """Test serialization of list."""
        event = {"items": ["item1", "item2", 3]}
        result = _serialize_event_data(event)

        assert result["items[0]"] == "item1"
        assert result["items[1]"] == "item2"
        assert result["items[2]"] == 3

    def test_serialize_event_data_filters_none(self) -> None:
        """Test that None values are filtered out."""
        event = {"key1": "value", "key2": None}
        result = _serialize_event_data(event)

        assert "key1" in result
        assert "key2" not in result

    def test_serialize_event_data_filters_private_attrs(self) -> None:
        """Test that private attributes (starting with _) are filtered."""
        event = Mock()
        event.__dict__ = {"public": "value", "_private": "hidden"}

        result = _serialize_event_data(event)

        assert "public" in result
        assert "_private" not in result

    def test_serialize_event_data_fallback_to_string(self) -> None:
        """Test fallback to string conversion."""
        event = 42  # Not a dict, dataclass, or object with __dict__

        result = _serialize_event_data(event)

        assert "value" in result or "42" in str(result.values())


@pytest.mark.skipif(
    not LIVEKIT_SESSION_AVAILABLE, reason="LiveKit session not available"
)
class TestSerializeValue:
    """Test _serialize_value function."""

    def test_serialize_value_none(self) -> None:
        """Test serialization of None."""
        result = _serialize_value(None)
        assert result is None

    def test_serialize_value_primitive(self) -> None:
        """Test serialization of primitive types."""
        assert _serialize_value("string") == "string"
        assert _serialize_value(42) == 42
        assert _serialize_value(3.14) == 3.14
        assert _serialize_value(True) is True

    def test_serialize_value_dict(self) -> None:
        """Test serialization of dictionary."""
        value = {"key1": "value1", "key2": {"nested": "value2"}}
        result = _serialize_value(value, prefix="test")

        assert result["test.key1"] == "value1"
        assert result["test.key2.nested"] == "value2"

    def test_serialize_value_list(self) -> None:
        """Test serialization of list."""
        value = ["item1", "item2", 3]
        result = _serialize_value(value, prefix="test")

        assert result["test[0]"] == "item1"
        assert result["test[1]"] == "item2"
        assert result["test[2]"] == 3

    def test_serialize_value_tuple(self) -> None:
        """Test serialization of tuple."""
        value = ("item1", "item2")
        result = _serialize_value(value)

        assert "[0]" in result or "item1" in str(result.values())
        assert "[1]" in result or "item2" in str(result.values())


@pytest.mark.skipif(
    not LIVEKIT_SESSION_AVAILABLE, reason="LiveKit session not available"
)
class TestSerializeChatItems:
    """Test _serialize_chat_items function."""

    def test_serialize_chat_items_empty(self) -> None:
        """Test serialization of empty chat items."""
        result = _serialize_chat_items([])
        assert result == {}

    def test_serialize_chat_items_messages(self) -> None:
        """Test serialization of chat messages."""
        message1 = Mock()
        message1.type = "message"
        message1.role = "user"
        message1.text_content = "Hello"

        message2 = Mock()
        message2.type = "message"
        message2.role = "assistant"
        message2.content = "Hi there"

        result = _serialize_chat_items([message1, message2])

        assert result["speech.chat_items.count"] == 2
        assert "speech.messages" in result
        assert len(result["speech.messages"]) == 2

    def test_serialize_chat_items_function_calls(self) -> None:
        """Test serialization of function calls."""
        func_call = Mock()
        func_call.type = "function_call"
        func_call.name = "get_weather"
        func_call.arguments = '{"city": "NYC"}'

        result = _serialize_chat_items([func_call])

        assert result["speech.chat_items.count"] == 1
        assert "speech.function_calls" in result
        assert len(result["speech.function_calls"]) == 1

    def test_serialize_chat_items_function_outputs(self) -> None:
        """Test serialization of function outputs."""
        func_output = Mock()
        func_output.type = "function_call_output"
        func_output.name = "get_weather"
        func_output.output = "Sunny, 72F"
        func_output.is_error = False

        result = _serialize_chat_items([func_output])

        assert result["speech.chat_items.count"] == 1
        assert "speech.function_outputs" in result
        assert len(result["speech.function_outputs"]) == 1

    def test_serialize_chat_items_infers_type_from_attributes(self) -> None:
        """Test that item type is inferred from attributes if type is missing."""
        message = Mock()
        del message.type  # Remove type attribute
        message.content = "Hello"
        message.role = "user"

        result = _serialize_chat_items([message])

        assert "speech.messages" in result


@pytest.mark.skipif(
    not LIVEKIT_SESSION_AVAILABLE, reason="LiveKit session not available"
)
class TestCreateEventSpan:
    """Test create_event_span function."""

    @patch("noveum_trace.integrations.livekit.livekit_utils.get_current_trace")
    @patch("noveum_trace.get_client")
    @patch("noveum_trace.integrations.livekit.livekit_utils.get_current_span")
    def test_create_event_span_with_trace(
        self,
        mock_get_span: Mock,
        mock_get_client: Mock,
        mock_get_trace: Mock,
        mock_trace: Mock,
        mock_client: Mock,
    ) -> None:
        """Test span creation when trace exists."""
        mock_get_trace.return_value = mock_trace
        mock_get_client.return_value = mock_client
        mock_get_span.return_value = None  # No current span

        # Create event as a simple dict-like object
        event = type("Event", (), {"field": "value"})()

        span = create_event_span("test_event", event)

        assert span is not None
        mock_client.start_span.assert_called_once()
        mock_client.finish_span.assert_called_once()

    @patch("noveum_trace.integrations.livekit.livekit_utils.get_current_trace")
    def test_create_event_span_without_trace(self, mock_get_trace: Mock) -> None:
        """Test span creation when no trace exists."""
        mock_get_trace.return_value = None

        event = Mock()
        span = create_event_span("test_event", event)

        assert span is None

    @patch("noveum_trace.integrations.livekit.livekit_utils.get_current_trace")
    @patch("noveum_trace.get_client")
    @patch("noveum_trace.integrations.livekit.livekit_utils.get_current_span")
    def test_create_event_span_with_parent(
        self,
        mock_get_span: Mock,
        mock_get_client: Mock,
        mock_get_trace: Mock,
        mock_trace: Mock,
        mock_client: Mock,
    ) -> None:
        """Test span creation with parent span."""
        mock_get_trace.return_value = mock_trace
        mock_get_client.return_value = mock_client

        mock_parent_span = Mock()
        mock_parent_span.span_id = "parent_123"
        mock_parent_span.name = "parent_span"
        mock_get_span.return_value = mock_parent_span

        # Create event as a simple object
        event = type("Event", (), {})()

        span = create_event_span("test_event", event)

        assert span is not None
        # Check that parent_span_id was passed
        call_args = mock_client.start_span.call_args
        assert call_args is not None
        # Verify parent_span_id was used (check both kwargs and args)
        if call_args.kwargs:
            assert call_args.kwargs.get(
                "parent_span_id"
            ) == "parent_123" or "parent_span_id" in str(call_args)


@pytest.mark.skipif(
    not LIVEKIT_SESSION_AVAILABLE, reason="LiveKit session not available"
)
class TestLiveKitTracingManager:
    """Test _LiveKitTracingManager class."""

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_init(self, mock_session: Mock) -> None:
        """Test manager initialization."""
        manager = _LiveKitTracingManager(session=mock_session)

        assert manager.session == mock_session
        assert manager.enabled is True
        assert manager.trace_name_prefix == "livekit"

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_init_with_custom_prefix(self, mock_session: Mock) -> None:
        """Test manager initialization with custom prefix."""
        manager = _LiveKitTracingManager(
            session=mock_session, trace_name_prefix="custom"
        )

        assert manager.trace_name_prefix == "custom"

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_init_disabled(self, mock_session: Mock) -> None:
        """Test manager initialization with tracing disabled."""
        manager = _LiveKitTracingManager(session=mock_session, enabled=False)

        assert manager.enabled is False

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_wrap_start_method(self, mock_session: Mock) -> None:
        """Test wrapping of session.start() method."""
        manager = _LiveKitTracingManager(session=mock_session)
        manager._wrap_start_method()

        assert manager.session.start != manager._original_start

    @pytest.mark.asyncio
    async def test_wrapped_start_creates_trace(
        self, mock_session: Mock, mock_client: Mock
    ) -> None:
        """Test that wrapped start() creates a trace."""
        mock_trace = Mock()
        mock_client.start_trace.return_value = mock_trace

        with patch(
            "noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True
        ):
            manager = _LiveKitTracingManager(session=mock_session)
            manager._wrap_start_method()

            # Configure mock agent - set tools to empty list to avoid iteration error
            mock_agent = Mock(spec=[])
            mock_agent.label = "TestAgent"
            mock_agent.tools = []
            mock_agent.instructions = None

            with patch(
                "noveum_trace.integrations.livekit.livekit_session.set_current_trace"
            ) as mock_set_trace:
                with patch(
                    "noveum_trace.integrations.livekit.livekit_session.asyncio.sleep",
                    new_callable=AsyncMock,
                ):
                    with patch("noveum_trace.get_client", return_value=mock_client):
                        manager._original_start = AsyncMock(return_value=None)
                        await manager.session.start(mock_agent)

            mock_client.start_trace.assert_called_once()
            mock_set_trace.assert_called_once_with(mock_trace)
            assert manager._trace == mock_trace

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @pytest.mark.asyncio
    async def test_wrapped_start_disabled(self, mock_session: Mock) -> None:
        """Test that wrapped start() doesn't create trace when disabled."""
        manager = _LiveKitTracingManager(session=mock_session, enabled=False)
        manager._wrap_start_method()

        # When disabled, _wrap_start_method returns early, so session.start is not wrapped
        # It should still be the original mock_session.start
        mock_agent = Mock()

        await manager.session.start(mock_agent)

        # Should call original start directly (not wrapped)
        mock_session.start.assert_called_once_with(mock_agent)

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_register_agent_session_handlers(self, mock_session: Mock) -> None:
        """Test registration of AgentSession event handlers."""
        manager = _LiveKitTracingManager(session=mock_session)
        manager._register_agent_session_handlers()

        # Check that session.on was called for each handler
        assert mock_session.on.call_count > 0
        assert len(manager._event_handlers) > 0

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_register_realtime_handlers(self, mock_session: Mock) -> None:
        """Test registration of RealtimeSession event handlers."""
        manager = _LiveKitTracingManager(session=mock_session)

        mock_realtime_session = Mock()
        mock_realtime_session.on = Mock()

        # Set _realtime_session before registering (as _setup_realtime_handlers does)
        manager._realtime_session = mock_realtime_session
        manager._register_realtime_handlers(mock_realtime_session)

        assert mock_realtime_session.on.call_count > 0
        assert len(manager._realtime_handlers) > 0
        assert manager._realtime_session == mock_realtime_session

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch("noveum_trace.integrations.livekit.livekit_session.create_event_span")
    @pytest.mark.asyncio
    async def test_event_handler_creates_span(
        self, mock_create_span: Mock, mock_session: Mock
    ) -> None:
        """Test that event handler creates span."""
        manager = _LiveKitTracingManager(session=mock_session)

        mock_span = Mock()
        mock_create_span.return_value = mock_span

        handler = manager._create_async_handler("test_event")
        mock_event = Mock()

        handler(mock_event)

        # Wait for async task to complete
        await asyncio.sleep(0.01)

        mock_create_span.assert_called_once_with(
            "test_event", mock_event, manager=manager
        )

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_cleanup(self, mock_session: Mock) -> None:
        """Test cleanup removes handlers and restores original start."""
        manager = _LiveKitTracingManager(session=mock_session)
        manager._wrap_start_method()
        manager._register_agent_session_handlers()

        original_start = manager._original_start

        manager.cleanup()

        # Check that handlers were removed
        assert mock_session.off.call_count > 0
        # Check that start method was restored
        assert manager.session.start == original_start


@pytest.mark.skipif(
    not LIVEKIT_SESSION_AVAILABLE, reason="LiveKit session not available"
)
class TestSetupLiveKitTracing:
    """Test setup_livekit_tracing function."""

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_setup_livekit_tracing(self, mock_session: Mock) -> None:
        """Test basic setup of LiveKit tracing."""
        manager = setup_livekit_tracing(mock_session)

        assert isinstance(manager, _LiveKitTracingManager)
        assert manager.session == mock_session
        assert mock_session.on.call_count > 0  # Handlers registered

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_setup_livekit_tracing_with_custom_prefix(self, mock_session: Mock) -> None:
        """Test setup with custom trace name prefix."""
        manager = setup_livekit_tracing(mock_session, trace_name_prefix="custom")

        assert manager.trace_name_prefix == "custom"

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_setup_livekit_tracing_disabled(self, mock_session: Mock) -> None:
        """Test setup with tracing disabled."""
        manager = setup_livekit_tracing(mock_session, enabled=False)

        assert manager.enabled is False

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_setup_livekit_tracing_basic(self, mock_session: Mock) -> None:
        """Test basic setup - full audio is handled by LiveKit's RecorderIO."""
        manager = setup_livekit_tracing(mock_session)

        # Manager should be created and enabled
        assert manager.enabled is True
        assert manager.session == mock_session


@pytest.mark.skipif(
    not LIVEKIT_SESSION_AVAILABLE, reason="LiveKit session not available"
)
class TestSerializeEventDataErrorHandling:
    """Test error handling in _serialize_event_data."""

    def test_serialize_event_data_exception_handling(self) -> None:
        """Test exception handling in _serialize_event_data."""
        event = Mock()
        event.model_dump = Mock(side_effect=Exception("Serialization error"))
        event.dict = Mock(side_effect=Exception("Serialization error"))
        event.__dict__ = {"key": "value"}

        # Should handle exception gracefully
        result = _serialize_event_data(event)

        # Should return fallback result
        assert isinstance(result, dict)

    def test_serialize_event_data_with_dict_attr(self) -> None:
        """Test serialization with object having __dict__ but no model_dump/dict."""
        event = Mock()
        del event.model_dump
        del event.dict
        event.__dict__ = {"public": "value", "_private": "hidden"}

        result = _serialize_event_data(event)

        assert "public" in result
        assert "_private" not in result

    def test_serialize_event_data_nested_pydantic(self) -> None:
        """Test serialization with nested Pydantic models."""
        nested_obj = Mock()
        nested_obj.model_dump = Mock(return_value={"nested_key": "nested_value"})

        event = Mock()
        event.model_dump = Mock(return_value={"outer": nested_obj})

        result = _serialize_event_data(event)

        assert "outer.nested_key" in result or "outer" in result

    def test_serialize_event_data_nested_dataclass(self) -> None:
        """Test serialization with nested dataclasses."""

        @dataclass
        class NestedEvent:
            nested_field: str

        @dataclass
        class OuterEvent:
            outer_field: str
            nested: NestedEvent

        nested = NestedEvent(nested_field="nested_value")
        event = OuterEvent(outer_field="outer_value", nested=nested)

        result = _serialize_event_data(event)

        assert "outer_field" in result
        assert "nested.nested_field" in result


@pytest.mark.skipif(
    not LIVEKIT_SESSION_AVAILABLE, reason="LiveKit session not available"
)
class TestSerializeValueEdgeCases:
    """Test edge cases in _serialize_value."""

    def test_serialize_value_with_dataclass(self) -> None:
        """Test _serialize_value with dataclass value."""

        @dataclass
        class TestData:
            field: str

        value = {"key": TestData(field="value")}
        result = _serialize_value(value, prefix="test")

        assert isinstance(result, dict)

    def test_serialize_value_with_dict_attr(self) -> None:
        """Test _serialize_value with object having __dict__."""
        obj = Mock()
        obj.__dict__ = {"attr": "value"}

        value = {"key": obj}
        result = _serialize_value(value, prefix="test")

        assert isinstance(result, dict)


@pytest.mark.skipif(
    not LIVEKIT_SESSION_AVAILABLE, reason="LiveKit session not available"
)
class TestSerializeChatItemsEdgeCases:
    """Test edge cases in _serialize_chat_items."""

    def test_serialize_chat_items_mixed_types(self) -> None:
        """Test serialization with mixed item types."""
        message = Mock()
        message.type = "message"
        message.role = "user"
        message.text_content = "Hello"

        func_call = Mock()
        func_call.type = "function_call"
        func_call.name = "test_func"
        func_call.arguments = '{"arg": "value"}'

        func_output = Mock()
        func_output.type = "function_call_output"
        func_output.name = "test_func"
        func_output.output = "result"
        func_output.is_error = False

        result = _serialize_chat_items([message, func_call, func_output])

        assert result["speech.chat_items.count"] == 3
        assert "speech.messages" in result
        assert "speech.function_calls" in result
        assert "speech.function_outputs" in result

    def test_serialize_chat_items_content_as_list_of_dicts(self) -> None:
        """Test serialization with content as list of dicts."""
        message = Mock()
        message.type = "message"
        message.role = "user"
        message.content = [{"text": "Hello"}, {"text": "World"}]

        result = _serialize_chat_items([message])

        assert "speech.messages" in result
        assert len(result["speech.messages"]) == 1

    def test_serialize_chat_items_with_interrupted_flag(self) -> None:
        """Test serialization with interrupted flag."""
        message = Mock()
        message.type = "message"
        message.role = "user"
        message.text_content = "Hello"
        message.interrupted = True

        result = _serialize_chat_items([message])

        assert "speech.messages" in result
        assert result["speech.messages"][0]["interrupted"] is True

    def test_serialize_chat_items_function_call_with_error(self) -> None:
        """Test serialization with function call output having error."""
        func_output = Mock()
        func_output.type = "function_call_output"
        func_output.name = "test_func"
        func_output.output = "Error occurred"
        func_output.is_error = True

        result = _serialize_chat_items([func_output])

        assert "speech.function_outputs" in result
        assert result["speech.function_outputs"][0]["is_error"] is True


@pytest.mark.skipif(
    not LIVEKIT_SESSION_AVAILABLE, reason="LiveKit session not available"
)
class TestCreateEventSpanErrorHandling:
    """Test error handling in create_event_span."""

    @patch("noveum_trace.integrations.livekit.livekit_utils.get_current_trace")
    @patch("noveum_trace.get_client")
    def test_create_event_span_get_client_fails(
        self, mock_get_client: Mock, mock_get_trace: Mock, mock_trace: Mock
    ) -> None:
        """Test create_event_span when get_client() fails."""
        mock_get_trace.return_value = mock_trace
        mock_get_client.side_effect = Exception("Client error")

        event = Mock()
        span = create_event_span("test_event", event)

        assert span is None

    @patch("noveum_trace.integrations.livekit.livekit_utils.get_current_trace")
    @patch("noveum_trace.get_client")
    @patch("noveum_trace.integrations.livekit.livekit_utils.get_current_span")
    def test_create_event_span_exception_handling(
        self,
        mock_get_span: Mock,
        mock_get_client: Mock,
        mock_get_trace: Mock,
        mock_trace: Mock,
        mock_client: Mock,
    ) -> None:
        """Test create_event_span exception handling."""
        mock_get_trace.return_value = mock_trace
        mock_get_client.return_value = mock_client
        mock_get_span.return_value = None
        mock_client.start_span.side_effect = Exception("Span creation error")

        event = Mock()
        span = create_event_span("test_event", event)

        assert span is None


@pytest.mark.skipif(
    not LIVEKIT_SESSION_AVAILABLE, reason="LiveKit session not available"
)
class TestCreateEventSpanParentResolution:
    """Test parent span resolution logic in create_event_span."""

    @patch("noveum_trace.integrations.livekit.livekit_utils.get_current_trace")
    @patch("noveum_trace.get_client")
    @patch("noveum_trace.integrations.livekit.livekit_utils.get_current_span")
    def test_metrics_collected_with_agent_state_span(
        self,
        mock_get_span: Mock,
        mock_get_client: Mock,
        mock_get_trace: Mock,
        mock_trace: Mock,
        mock_client: Mock,
    ) -> None:
        """Test metrics_collected events with _last_agent_state_changed_span_id set."""
        mock_get_trace.return_value = mock_trace
        mock_get_client.return_value = mock_client
        mock_get_span.return_value = None

        manager = Mock()
        manager._last_agent_state_changed_span_id = "agent_span_123"

        event = Mock()
        span = create_event_span("metrics_collected", event, manager=manager)

        assert span is not None
        call_args = mock_client.start_span.call_args
        assert call_args is not None

    @patch("noveum_trace.integrations.livekit.livekit_utils.get_current_trace")
    @patch("noveum_trace.get_client")
    @patch("noveum_trace.integrations.livekit.livekit_utils.get_current_span")
    def test_metrics_collected_without_agent_state_span(
        self,
        mock_get_span: Mock,
        mock_get_client: Mock,
        mock_get_trace: Mock,
        mock_trace: Mock,
        mock_client: Mock,
    ) -> None:
        """Test metrics_collected events without _last_agent_state_changed_span_id."""
        mock_get_trace.return_value = mock_trace
        mock_get_client.return_value = mock_client
        mock_get_span.return_value = None

        manager = Mock()
        manager._last_agent_state_changed_span_id = None

        event = Mock()
        span = create_event_span("metrics_collected", event, manager=manager)

        assert span is not None
        # Should use trace.create_span directly
        mock_trace.create_span.assert_called_once()

    @patch("noveum_trace.integrations.livekit.livekit_utils.get_current_trace")
    @patch("noveum_trace.get_client")
    @patch("noveum_trace.integrations.livekit.livekit_utils.get_current_span")
    @patch("noveum_trace.integrations.livekit.livekit_utils.asyncio.create_task")
    def test_speech_created_with_metrics_current_span(
        self,
        mock_create_task: Mock,
        mock_get_span: Mock,
        mock_get_client: Mock,
        mock_get_trace: Mock,
    ) -> None:
        """Test speech_created events when current span is metrics_collected."""
        # Create mock trace and client inline (don't use fixtures with conflicting names)
        trace = Mock()
        trace.trace_id = "test_trace_123"
        trace.create_span = Mock(return_value=Mock())
        mock_get_trace.return_value = trace

        client = Mock()
        mock_span = Mock()
        mock_span.span_id = "span_123"
        mock_span.attributes = {}
        mock_span.set_status = Mock()
        client.start_span = Mock(return_value=mock_span)
        client.finish_span = Mock()
        mock_get_client.return_value = client

        mock_current_span = Mock()
        mock_current_span.name = "livekit.metrics_collected"
        mock_current_span.span_id = "metrics_span_123"
        mock_get_span.return_value = mock_current_span

        # Manager needs proper attributes for speech_created handling
        manager = Mock()
        manager._last_agent_state_changed_span_id = "agent_span_123"
        manager._available_tools = []  # Empty list, not Mock
        # Mock session.history for conversation history
        mock_history = Mock()
        mock_history.to_dict.return_value = {"items": []}
        manager.session = Mock()
        manager.session.history = mock_history

        event = Mock()
        # Ensure event can be serialized
        event.__dict__ = {"field": "value"}

        span = create_event_span("speech_created", event, manager=manager)

        assert span is not None

    @patch("noveum_trace.integrations.livekit.livekit_utils.get_current_trace")
    @patch("noveum_trace.get_client")
    @patch("noveum_trace.integrations.livekit.livekit_utils.get_current_span")
    def test_speech_created_normal_parent(
        self,
        mock_get_span: Mock,
        mock_get_client: Mock,
        mock_get_trace: Mock,
        mock_trace: Mock,
        mock_client: Mock,
    ) -> None:
        """Test speech_created events with normal parent resolution."""
        mock_get_trace.return_value = mock_trace
        mock_get_client.return_value = mock_client

        mock_current_span = Mock()
        mock_current_span.name = "livekit.user_state_changed"
        mock_current_span.span_id = "parent_span_123"
        mock_get_span.return_value = mock_current_span

        event = Mock()
        span = create_event_span("speech_created", event)

        assert span is not None

    @patch("noveum_trace.integrations.livekit.livekit_utils.get_current_trace")
    @patch("noveum_trace.get_client")
    @patch("noveum_trace.integrations.livekit.livekit_utils.get_current_span")
    def test_other_event_with_metrics_current_span(
        self,
        mock_get_span: Mock,
        mock_get_client: Mock,
        mock_get_trace: Mock,
        mock_trace: Mock,
        mock_client: Mock,
    ) -> None:
        """Test other events when current span is metrics_collected."""
        mock_get_trace.return_value = mock_trace
        mock_get_client.return_value = mock_client

        mock_current_span = Mock()
        mock_current_span.name = "livekit.metrics_collected"
        mock_current_span.span_id = "metrics_span_123"
        mock_get_span.return_value = mock_current_span

        manager = Mock()
        manager._last_agent_state_changed_span_id = "agent_span_123"

        event = Mock()
        span = create_event_span("user_state_changed", event, manager=manager)

        assert span is not None

    @patch("noveum_trace.integrations.livekit.livekit_utils.get_current_trace")
    @patch("noveum_trace.get_client")
    def test_error_event_sets_error_status(
        self,
        mock_get_client: Mock,
        mock_get_trace: Mock,
        mock_trace: Mock,
        mock_client: Mock,
    ) -> None:
        """Test error events set error status."""
        mock_get_trace.return_value = mock_trace
        mock_get_client.return_value = mock_client

        mock_span = Mock()
        mock_span.span_id = "span_123"
        mock_span.set_status = Mock()
        mock_client.start_span.return_value = mock_span

        event = Mock()
        event.error = "Test error"

        span = create_event_span("error", event)

        assert span is not None
        mock_span.set_status.assert_called_once()


@pytest.mark.skipif(
    not LIVEKIT_SESSION_AVAILABLE, reason="LiveKit session not available"
)
class TestEventHandlers:
    """Test all event handlers."""

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch("noveum_trace.integrations.livekit.livekit_session.create_event_span")
    @pytest.mark.asyncio
    async def test_on_user_state_changed(
        self, mock_create_span: Mock, mock_session: Mock
    ) -> None:
        """Test _on_user_state_changed handler."""
        manager = _LiveKitTracingManager(session=mock_session)
        event = Mock()

        manager._on_user_state_changed(event)

        await asyncio.sleep(0.01)
        mock_create_span.assert_called_once_with(
            "user_state_changed", event, manager=manager
        )

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch("noveum_trace.integrations.livekit.livekit_session.create_event_span")
    @pytest.mark.asyncio
    async def test_on_agent_state_changed(
        self, mock_create_span: Mock, mock_session: Mock
    ) -> None:
        """Test _on_agent_state_changed handler with additional work."""
        manager = _LiveKitTracingManager(session=mock_session)
        manager._try_setup_realtime_handlers_later = Mock()  # type: ignore[method-assign]
        event = Mock()

        manager._on_agent_state_changed(event)

        await asyncio.sleep(0.01)
        mock_create_span.assert_called_once_with(
            "agent_state_changed", event, manager=manager
        )
        manager._try_setup_realtime_handlers_later.assert_called_once()

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch("noveum_trace.integrations.livekit.livekit_session.create_event_span")
    @pytest.mark.asyncio
    async def test_on_user_input_transcribed(
        self, mock_create_span: Mock, mock_session: Mock
    ) -> None:
        """Test _on_user_input_transcribed handler."""
        manager = _LiveKitTracingManager(session=mock_session)
        event = Mock()

        manager._on_user_input_transcribed(event)

        await asyncio.sleep(0.01)
        mock_create_span.assert_called_once_with(
            "user_input_transcribed", event, manager=manager
        )

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch("noveum_trace.integrations.livekit.livekit_session.create_event_span")
    @pytest.mark.asyncio
    async def test_on_conversation_item_added(
        self, mock_create_span: Mock, mock_session: Mock
    ) -> None:
        """Test _on_conversation_item_added handler."""
        manager = _LiveKitTracingManager(session=mock_session)
        event = Mock()

        manager._on_conversation_item_added(event)

        await asyncio.sleep(0.01)
        mock_create_span.assert_called_once_with(
            "conversation_item_added", event, manager=manager
        )

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch("noveum_trace.integrations.livekit.livekit_session.create_event_span")
    @pytest.mark.asyncio
    async def test_on_agent_false_interruption(
        self, mock_create_span: Mock, mock_session: Mock
    ) -> None:
        """Test _on_agent_false_interruption handler."""
        manager = _LiveKitTracingManager(session=mock_session)
        event = Mock()

        manager._on_agent_false_interruption(event)

        await asyncio.sleep(0.01)
        mock_create_span.assert_called_once_with(
            "agent_false_interruption", event, manager=manager
        )

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch("noveum_trace.integrations.livekit.livekit_session.create_event_span")
    @pytest.mark.asyncio
    async def test_on_function_tools_executed(
        self, mock_create_span: Mock, mock_session: Mock
    ) -> None:
        """Test _on_function_tools_executed handler - calls create_event_span as fallback when no pending span."""
        manager = _LiveKitTracingManager(session=mock_session)
        # Ensure no pending generation span so fallback path is taken
        manager._pending_generation_span = None
        event = Mock()
        event.results = []  # No results to process

        manager._on_function_tools_executed(event)

        await asyncio.sleep(0.01)
        mock_create_span.assert_called_once_with(
            "function_tools_executed", event, manager=manager
        )

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch("noveum_trace.integrations.livekit.livekit_session.create_event_span")
    @pytest.mark.asyncio
    async def test_on_metrics_collected(
        self, mock_create_span: Mock, mock_session: Mock
    ) -> None:
        """Test _on_metrics_collected handler."""
        manager = _LiveKitTracingManager(session=mock_session)
        event = Mock()

        manager._on_metrics_collected(event)

        await asyncio.sleep(0.01)
        mock_create_span.assert_called_once_with(
            "metrics_collected", event, manager=manager
        )

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch("noveum_trace.integrations.livekit.livekit_session.create_event_span")
    @pytest.mark.asyncio
    async def test_on_error(self, mock_create_span: Mock, mock_session: Mock) -> None:
        """Test _on_error handler."""
        manager = _LiveKitTracingManager(session=mock_session)
        event = Mock()

        manager._on_error(event)

        await asyncio.sleep(0.01)
        mock_create_span.assert_called_once_with("error", event, manager=manager)


@pytest.mark.skipif(
    not LIVEKIT_SESSION_AVAILABLE, reason="LiveKit session not available"
)
class TestRealtimeEventHandlers:
    """Test RealtimeSession event handlers."""

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch("noveum_trace.integrations.livekit.livekit_session.create_event_span")
    @pytest.mark.asyncio
    async def test_on_input_speech_started(
        self, mock_create_span: Mock, mock_session: Mock
    ) -> None:
        """Test _on_input_speech_started handler."""
        manager = _LiveKitTracingManager(session=mock_session)
        event = Mock()

        manager._on_input_speech_started(event)

        await asyncio.sleep(0.01)
        mock_create_span.assert_called_once_with(
            "realtime.input_speech_started", event, manager=manager
        )

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch("noveum_trace.integrations.livekit.livekit_session.create_event_span")
    @pytest.mark.asyncio
    async def test_on_input_speech_stopped(
        self, mock_create_span: Mock, mock_session: Mock
    ) -> None:
        """Test _on_input_speech_stopped handler."""
        manager = _LiveKitTracingManager(session=mock_session)
        event = Mock()

        manager._on_input_speech_stopped(event)

        await asyncio.sleep(0.01)
        mock_create_span.assert_called_once_with(
            "realtime.input_speech_stopped", event, manager=manager
        )

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch("noveum_trace.integrations.livekit.livekit_session.create_event_span")
    @pytest.mark.asyncio
    async def test_on_input_audio_transcription_completed(
        self, mock_create_span: Mock, mock_session: Mock
    ) -> None:
        """Test _on_input_audio_transcription_completed handler."""
        manager = _LiveKitTracingManager(session=mock_session)
        event = Mock()

        manager._on_input_audio_transcription_completed(event)

        await asyncio.sleep(0.01)
        mock_create_span.assert_called_once_with(
            "realtime.input_audio_transcription_completed", event, manager=manager
        )

    @pytest.mark.asyncio
    async def test_on_generation_created(
        self, mock_session: Mock, mock_client: Mock
    ) -> None:
        """Test _on_generation_created handler - creates span directly without using create_event_span."""
        mock_trace = Mock()
        mock_span = Mock()
        mock_span.span_id = "test_span"
        mock_span.attributes = {}
        mock_client.start_span.return_value = mock_span

        # Mock session.history for conversation history access
        mock_history = Mock()
        mock_history.to_dict.return_value = {"items": []}
        mock_session.history = mock_history

        with patch(
            "noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True
        ):
            manager = _LiveKitTracingManager(session=mock_session)

            event = Mock()
            event.__dict__ = {"field": "value"}

            # Patch at the location where it's used in the async handler
            with patch(
                "noveum_trace.core.context.get_current_trace", return_value=mock_trace
            ):
                with patch("noveum_trace.get_client", return_value=mock_client):
                    manager._on_generation_created(event)
                    await asyncio.sleep(0.05)  # Give async task more time

        # _on_generation_created uses client.start_span directly, not create_event_span
        mock_client.start_span.assert_called_once()
        call_kwargs = mock_client.start_span.call_args
        assert call_kwargs is not None
        assert "livekit.realtime.generation_created" in str(call_kwargs)

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch("noveum_trace.integrations.livekit.livekit_session.create_event_span")
    @pytest.mark.asyncio
    async def test_on_session_reconnected(
        self, mock_create_span: Mock, mock_session: Mock
    ) -> None:
        """Test _on_session_reconnected handler."""
        manager = _LiveKitTracingManager(session=mock_session)
        event = Mock()

        manager._on_session_reconnected(event)

        await asyncio.sleep(0.01)
        mock_create_span.assert_called_once_with(
            "realtime.session_reconnected", event, manager=manager
        )

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch("noveum_trace.integrations.livekit.livekit_session.create_event_span")
    @pytest.mark.asyncio
    async def test_on_realtime_metrics_collected(
        self, mock_create_span: Mock, mock_session: Mock
    ) -> None:
        """Test _on_realtime_metrics_collected handler."""
        manager = _LiveKitTracingManager(session=mock_session)
        event = Mock()

        manager._on_realtime_metrics_collected(event)

        await asyncio.sleep(0.01)
        mock_create_span.assert_called_once_with(
            "realtime.metrics_collected", event, manager=manager
        )

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch("noveum_trace.integrations.livekit.livekit_session.create_event_span")
    @pytest.mark.asyncio
    async def test_on_realtime_error(
        self, mock_create_span: Mock, mock_session: Mock
    ) -> None:
        """Test _on_realtime_error handler."""
        manager = _LiveKitTracingManager(session=mock_session)
        event = Mock()

        manager._on_realtime_error(event)

        await asyncio.sleep(0.01)
        mock_create_span.assert_called_once_with(
            "realtime.error", event, manager=manager
        )


@pytest.mark.skipif(
    not LIVEKIT_SESSION_AVAILABLE, reason="LiveKit session not available"
)
class TestBackgroundTasks:
    """Test background task functions."""

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch("noveum_trace.integrations.livekit.livekit_utils._serialize_chat_items")
    @pytest.mark.asyncio
    async def test_update_speech_span_with_chat_items_success(
        self, mock_serialize: Mock, mock_session: Mock
    ) -> None:
        """Test update_speech_span_with_chat_items successful update."""
        from noveum_trace.integrations.livekit.livekit_utils import (
            update_speech_span_with_chat_items,
        )

        manager = _LiveKitTracingManager(session=mock_session)
        speech_handle = AsyncMock()
        speech_handle.id = "speech_123"
        speech_handle.wait_for_playout = AsyncMock()
        speech_handle.chat_items = [Mock(), Mock()]

        span = Mock()
        span.span_id = "span_123"
        span.attributes = {}

        manager._speech_spans["speech_123"] = span

        mock_serialize.return_value = {"chat.item": "value"}

        await update_speech_span_with_chat_items(speech_handle, span, manager)

        assert "speech_123" not in manager._speech_spans
        assert "chat.item" in span.attributes

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @pytest.mark.asyncio
    async def test_update_speech_span_with_chat_items_empty(
        self, mock_session: Mock
    ) -> None:
        """Test update_speech_span_with_chat_items with empty chat_items."""
        from noveum_trace.integrations.livekit.livekit_utils import (
            update_speech_span_with_chat_items,
        )

        manager = _LiveKitTracingManager(session=mock_session)
        speech_handle = AsyncMock()
        speech_handle.id = "speech_123"
        speech_handle.wait_for_playout = AsyncMock()
        speech_handle.chat_items = []

        span = Mock()
        span.span_id = "span_123"
        span.attributes = {}

        manager._speech_spans["speech_123"] = span

        await update_speech_span_with_chat_items(speech_handle, span, manager)

        assert "speech_123" not in manager._speech_spans

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @pytest.mark.asyncio
    async def test_update_speech_span_with_chat_items_exception(
        self, mock_session: Mock
    ) -> None:
        """Test update_speech_span_with_chat_items exception handling."""
        from noveum_trace.integrations.livekit.livekit_utils import (
            update_speech_span_with_chat_items,
        )

        manager = _LiveKitTracingManager(session=mock_session)
        speech_handle = AsyncMock()
        speech_handle.id = "speech_123"
        speech_handle.wait_for_playout = AsyncMock(
            side_effect=Exception("Playout error")
        )

        span = Mock()
        span.span_id = "span_123"
        span.attributes = {}

        manager._speech_spans["speech_123"] = span

        await update_speech_span_with_chat_items(speech_handle, span, manager)

        # Should still remove from tracking
        assert "speech_123" not in manager._speech_spans

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @pytest.mark.asyncio
    async def test_update_speech_span_not_in_tracking(self, mock_session: Mock) -> None:
        """Test update_speech_span_with_chat_items when not in tracking dict."""
        from noveum_trace.integrations.livekit.livekit_utils import (
            update_speech_span_with_chat_items,
        )

        manager = _LiveKitTracingManager(session=mock_session)
        speech_handle = AsyncMock()
        speech_handle.id = "speech_123"
        speech_handle.wait_for_playout = AsyncMock()
        speech_handle.chat_items = []

        span = Mock()
        span.span_id = "span_123"
        span.attributes = {}

        # Not in tracking dict
        await update_speech_span_with_chat_items(speech_handle, span, manager)

        # Should not raise error

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch(
        "noveum_trace.integrations.livekit.livekit_session.asyncio.sleep",
        new_callable=AsyncMock,
    )
    @pytest.mark.asyncio
    async def test_update_span_with_system_prompt_success(
        self, mock_sleep: AsyncMock, mock_session: Mock
    ) -> None:
        """Test _update_span_with_system_prompt successful extraction."""
        from noveum_trace.integrations.livekit.livekit_utils import (
            _update_span_with_system_prompt,
        )

        manager = _LiveKitTracingManager(session=mock_session)
        agent_activity = Mock()
        agent = Mock()
        agent.instructions = "Test system prompt"
        agent_activity._agent = agent
        manager.session.agent_activity = agent_activity

        span = Mock()
        span.attributes = {}

        await _update_span_with_system_prompt(span, manager, max_wait_seconds=1.0)

        assert span.attributes["llm.system_prompt"] == "Test system prompt"

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch(
        "noveum_trace.integrations.livekit.livekit_session.asyncio.sleep",
        new_callable=AsyncMock,
    )
    @pytest.mark.asyncio
    async def test_update_span_with_system_prompt_timeout(
        self, mock_sleep: AsyncMock, mock_session: Mock
    ) -> None:
        """Test _update_span_with_system_prompt timeout scenario."""
        from noveum_trace.integrations.livekit.livekit_utils import (
            _update_span_with_system_prompt,
        )

        manager = _LiveKitTracingManager(session=mock_session)
        manager.session.agent_activity = None

        span = Mock()
        span.attributes = {}

        # Mock time to simulate timeout
        with patch("asyncio.get_event_loop") as mock_loop:
            mock_event_loop = Mock()
            mock_event_loop.time.side_effect = [0.0, 6.0]  # Start and after timeout
            mock_loop.return_value = mock_event_loop

            await _update_span_with_system_prompt(span, manager, max_wait_seconds=5.0)

        assert "llm.system_prompt" not in span.attributes

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch(
        "noveum_trace.integrations.livekit.livekit_session.asyncio.sleep",
        new_callable=AsyncMock,
    )
    @pytest.mark.asyncio
    async def test_update_span_with_system_prompt_via_activity_attr(
        self, mock_sleep: AsyncMock, mock_session: Mock
    ) -> None:
        """Test _update_span_with_system_prompt via _activity attribute."""
        from noveum_trace.integrations.livekit.livekit_utils import (
            _update_span_with_system_prompt,
        )

        manager = _LiveKitTracingManager(session=mock_session)
        agent_activity = Mock()
        agent = Mock()
        agent.instructions = "Test prompt"
        agent_activity._agent = agent
        # agent_activity property not available, but _activity is
        del manager.session.agent_activity
        manager.session._activity = agent_activity

        span = Mock()
        span.attributes = {}

        await _update_span_with_system_prompt(span, manager, max_wait_seconds=1.0)

        assert span.attributes["llm.system_prompt"] == "Test prompt"

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch(
        "noveum_trace.integrations.livekit.livekit_session.asyncio.sleep",
        new_callable=AsyncMock,
    )
    @pytest.mark.asyncio
    async def test_update_span_with_system_prompt_no_prompt(
        self, mock_sleep: AsyncMock, mock_session: Mock
    ) -> None:
        """Test _update_span_with_system_prompt when no system prompt found."""
        from noveum_trace.integrations.livekit.livekit_utils import (
            _update_span_with_system_prompt,
        )

        manager = _LiveKitTracingManager(session=mock_session)
        agent_activity = Mock()
        agent = Mock()
        agent.instructions = None
        agent._instructions = None
        agent_activity._agent = agent
        manager.session.agent_activity = agent_activity

        span = Mock()
        span.attributes = {}

        await _update_span_with_system_prompt(span, manager, max_wait_seconds=1.0)

        assert "llm.system_prompt" not in span.attributes

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch(
        "noveum_trace.integrations.livekit.livekit_session.asyncio.sleep",
        new_callable=AsyncMock,
    )
    @pytest.mark.asyncio
    async def test_update_span_with_system_prompt_exception(
        self, mock_sleep: AsyncMock, mock_session: Mock
    ) -> None:
        """Test _update_span_with_system_prompt exception handling."""
        from noveum_trace.integrations.livekit.livekit_utils import (
            _update_span_with_system_prompt,
        )

        manager = _LiveKitTracingManager(session=mock_session)
        manager.session.agent_activity = Mock(side_effect=Exception("Error"))

        span = Mock()
        span.attributes = {}

        # Should not raise exception
        await _update_span_with_system_prompt(span, manager, max_wait_seconds=0.1)


@pytest.mark.skipif(
    not LIVEKIT_SESSION_AVAILABLE, reason="LiveKit session not available"
)
class TestCloseEventHandling:
    """Test close event handling."""

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch("noveum_trace.integrations.livekit.livekit_session.create_event_span")
    @patch("noveum_trace.get_client")
    @pytest.mark.asyncio
    async def test_on_close_with_error_reason(
        self, mock_get_client: Mock, mock_create_span: Mock, mock_session: Mock
    ) -> None:
        """Test _on_close with CloseReason.ERROR."""
        try:
            from livekit.agents.voice.events import CloseReason
        except ImportError:
            pytest.skip("CloseReason not available")

        # Mock session.history for conversation history access
        mock_history = Mock()
        mock_history.to_dict.return_value = {"items": []}
        mock_session.history = mock_history
        mock_session._recorder_io = None  # No recording

        manager = _LiveKitTracingManager(session=mock_session)
        mock_trace = Mock()
        mock_trace.set_status = Mock()
        manager._trace = mock_trace

        mock_client = Mock()
        mock_client.finish_trace = Mock()
        mock_get_client.return_value = mock_client

        event = Mock()
        event.reason = CloseReason.ERROR
        event.error = "Test error"

        manager._on_close(event)

        await asyncio.sleep(0.05)  # Give more time for async task
        mock_create_span.assert_called_once_with("close", event, manager=manager)
        # Use stored reference since manager._trace is set to None after finish_trace
        mock_trace.set_status.assert_called_once()

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch("noveum_trace.integrations.livekit.livekit_session.create_event_span")
    @patch("noveum_trace.get_client")
    @pytest.mark.asyncio
    async def test_on_close_with_job_shutdown(
        self, mock_get_client: Mock, mock_create_span: Mock, mock_session: Mock
    ) -> None:
        """Test _on_close with CloseReason.JOB_SHUTDOWN."""
        try:
            from livekit.agents.voice.events import CloseReason
        except ImportError:
            pytest.skip("CloseReason not available")

        # Mock session.history for conversation history access
        mock_history = Mock()
        mock_history.to_dict.return_value = {"items": []}
        mock_session.history = mock_history
        mock_session._recorder_io = None  # No recording

        manager = _LiveKitTracingManager(session=mock_session)
        mock_trace = Mock()
        mock_trace.set_status = Mock()
        manager._trace = mock_trace

        mock_client = Mock()
        mock_client.finish_trace = Mock()
        mock_get_client.return_value = mock_client

        event = Mock()
        event.reason = CloseReason.JOB_SHUTDOWN

        manager._on_close(event)

        await asyncio.sleep(0.05)  # Give more time for async task
        mock_create_span.assert_called_once()
        # Use stored reference since manager._trace is set to None after finish_trace
        mock_trace.set_status.assert_called_once()

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch("noveum_trace.integrations.livekit.livekit_session.create_event_span")
    @patch("noveum_trace.get_client")
    @pytest.mark.asyncio
    async def test_on_close_without_livekit(
        self, mock_get_client: Mock, mock_create_span: Mock, mock_session: Mock
    ) -> None:
        """Test _on_close when LiveKit not available."""
        # Mock session.history for conversation history access
        mock_history = Mock()
        mock_history.to_dict.return_value = {"items": []}
        mock_session.history = mock_history
        mock_session._recorder_io = None  # No recording

        manager = _LiveKitTracingManager(session=mock_session)
        mock_trace = Mock()
        mock_trace.set_status = Mock()
        manager._trace = mock_trace

        mock_client = Mock()
        mock_client.finish_trace = Mock()
        mock_get_client.return_value = mock_client

        event = Mock()
        event.error = "Test error"

        with patch(
            "noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", False
        ):
            manager._on_close(event)

        await asyncio.sleep(0.05)  # Give more time for async task
        mock_create_span.assert_called_once()
        # Use stored reference since manager._trace is set to None after finish_trace
        mock_trace.set_status.assert_called_once()

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch("noveum_trace.integrations.livekit.livekit_session.create_event_span")
    @patch("noveum_trace.get_client")
    @pytest.mark.asyncio
    async def test_on_close_exception_handling(
        self, mock_get_client: Mock, mock_create_span: Mock, mock_session: Mock
    ) -> None:
        """Test _on_close exception handling."""
        manager = _LiveKitTracingManager(session=mock_session)
        manager._trace = Mock()
        manager._trace.set_status = Mock()

        mock_client = Mock()
        mock_client.finish_trace = Mock(side_effect=Exception("Finish error"))
        mock_get_client.return_value = mock_client

        event = Mock()

        # Should not raise exception
        manager._on_close(event)

        await asyncio.sleep(0.01)


@pytest.mark.skipif(
    not LIVEKIT_SESSION_AVAILABLE, reason="LiveKit session not available"
)
class TestRealtimeSessionSetup:
    """Test RealtimeSession setup methods."""

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_setup_realtime_handlers_when_available(self, mock_session: Mock) -> None:
        """Test _setup_realtime_handlers when agent_activity available."""
        manager = _LiveKitTracingManager(session=mock_session)

        mock_agent_activity = Mock()
        mock_realtime_session = Mock()
        mock_realtime_session.on = Mock()
        mock_agent_activity.realtime_llm_session = Mock(
            return_value=mock_realtime_session
        )
        manager.session.agent_activity = mock_agent_activity

        manager._setup_realtime_handlers()

        assert manager._realtime_session == mock_realtime_session
        assert mock_realtime_session.on.call_count > 0

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_setup_realtime_handlers_when_none(self, mock_session: Mock) -> None:
        """Test _setup_realtime_handlers when realtime_llm_session returns None."""
        manager = _LiveKitTracingManager(session=mock_session)

        mock_agent_activity = Mock()
        mock_agent_activity.realtime_llm_session = Mock(return_value=None)
        manager.session.agent_activity = mock_agent_activity

        manager._setup_realtime_handlers()

        assert manager._realtime_session is None

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_try_setup_realtime_handlers_later_when_setup(
        self, mock_session: Mock
    ) -> None:
        """Test _try_setup_realtime_handlers_later when already set up."""
        manager = _LiveKitTracingManager(session=mock_session)
        manager._realtime_session = Mock()

        manager._try_setup_realtime_handlers_later()

        # Should not call _setup_realtime_handlers again
        assert manager._realtime_session is not None

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_register_realtime_handlers_exception(self, mock_session: Mock) -> None:
        """Test _register_realtime_handlers exception handling."""
        manager = _LiveKitTracingManager(session=mock_session)

        mock_realtime_session = Mock()
        mock_realtime_session.on = Mock(side_effect=Exception("Handler error"))

        # Should not raise exception
        manager._register_realtime_handlers(mock_realtime_session)


@pytest.mark.skipif(
    not LIVEKIT_SESSION_AVAILABLE, reason="LiveKit session not available"
)
class TestTraceCreationEdgeCases:
    """Test trace creation edge cases."""

    @pytest.mark.asyncio
    async def test_wrapped_start_with_job_context(
        self, mock_session: Mock, mock_client: Mock
    ) -> None:
        """Test wrapped_start with job context available."""
        mock_trace = Mock()
        mock_client.start_trace.return_value = mock_trace

        with patch(
            "noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True
        ):
            manager = _LiveKitTracingManager(session=mock_session)
            manager._wrap_start_method()

            # Configure mock agent properly
            mock_agent = Mock(spec=[])
            mock_agent.label = "TestAgent"
            mock_agent.tools = []
            mock_agent.instructions = None

            with (
                patch(
                    "noveum_trace.integrations.livekit.livekit_session.set_current_trace"
                ),
                patch(
                    "noveum_trace.integrations.livekit.livekit_session.asyncio.sleep",
                    new_callable=AsyncMock,
                ),
                patch("noveum_trace.get_client", return_value=mock_client),
            ):
                # Narrow the skip guard to dependency resolution only: a missing
                # or broken livekit.agents namespace raises AttributeError when
                # the patch is entered. Test logic/assertions run outside the
                # guard so a real failure there is not masked as a skip.
                job_ctx_patch = patch("livekit.agents.get_job_context", create=True)
                try:
                    mock_get_job_context = job_ctx_patch.__enter__()
                except (ImportError, ModuleNotFoundError, AttributeError):
                    pytest.skip("livekit.agents not available")
                try:
                    mock_job_ctx = Mock()
                    mock_job = Mock()
                    mock_job.id = "job_123"
                    mock_job_ctx.job = mock_job
                    mock_get_job_context.return_value = mock_job_ctx

                    manager._original_start = AsyncMock(return_value=None)

                    await manager.session.start(mock_agent)

                    mock_client.start_trace.assert_called_once()
                    # Check that job context was used in trace name
                    call_args = mock_client.start_trace.call_args
                    assert call_args is not None
                finally:
                    job_ctx_patch.__exit__(None, None, None)

    @pytest.mark.parametrize(
        ("job_room", "connected_room", "expected"),
        [
            ("room-from-job", "", "room-from-job"),
            ("", "room-from-connection", "room-from-connection"),
            ("", "", None),
        ],
    )
    def test_job_room_name_is_known_before_connecting(
        self, job_room: str, connected_room: str, expected: Optional[str]
    ) -> None:
        """The room name must not depend on ctx.connect() having run."""
        job_ctx = SimpleNamespace(
            job=SimpleNamespace(room=SimpleNamespace(name=job_room)),
            room=SimpleNamespace(name=connected_room),
        )
        assert _job_room_name(job_ctx) == expected

    @pytest.mark.asyncio
    async def test_wrapped_start_with_instructions_via_private(
        self, mock_session: Mock, mock_client: Mock
    ) -> None:
        """Test wrapped_start with agent instructions via _instructions."""
        mock_trace = Mock()
        mock_client.start_trace.return_value = mock_trace

        with patch(
            "noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True
        ):
            manager = _LiveKitTracingManager(session=mock_session)
            manager._wrap_start_method()

            # Configure mock agent properly
            mock_agent = Mock(spec=[])
            mock_agent.label = "TestAgent"
            mock_agent.tools = []
            mock_agent.instructions = None
            mock_agent._instructions = "Private instructions"

            with patch(
                "noveum_trace.integrations.livekit.livekit_session.set_current_trace"
            ):
                with patch(
                    "noveum_trace.integrations.livekit.livekit_session.asyncio.sleep",
                    new_callable=AsyncMock,
                ):
                    with patch("noveum_trace.get_client", return_value=mock_client):
                        manager._original_start = AsyncMock(return_value=None)
                        await manager.session.start(mock_agent)

            mock_client.start_trace.assert_called_once()
            call_args = mock_client.start_trace.call_args
            assert call_args is not None

    @pytest.mark.asyncio
    async def test_wrapped_start_when_get_job_context_fails(
        self, mock_session: Mock, mock_client: Mock
    ) -> None:
        """Test wrapped_start when get_job_context fails."""
        mock_trace = Mock()
        mock_client.start_trace.return_value = mock_trace

        with patch(
            "noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True
        ):
            manager = _LiveKitTracingManager(session=mock_session)
            manager._wrap_start_method()

            # Configure mock agent properly
            mock_agent = Mock(spec=[])
            mock_agent.label = "TestAgent"
            mock_agent.tools = []
            mock_agent.instructions = None

            with (
                patch(
                    "noveum_trace.integrations.livekit.livekit_session.set_current_trace"
                ),
                patch(
                    "noveum_trace.integrations.livekit.livekit_session.asyncio.sleep",
                    new_callable=AsyncMock,
                ),
                patch("noveum_trace.get_client", return_value=mock_client),
            ):
                # Narrow the skip guard to dependency resolution only (see the
                # sibling test above); assertions run outside the guard.
                job_ctx_patch = patch("livekit.agents.get_job_context", create=True)
                try:
                    mock_get_job = job_ctx_patch.__enter__()
                except (ImportError, ModuleNotFoundError, AttributeError):
                    pytest.skip("livekit.agents not available")
                try:
                    mock_get_job.side_effect = Exception("Job context error")

                    manager._original_start = AsyncMock(return_value=None)

                    await manager.session.start(mock_agent)

                    mock_client.start_trace.assert_called_once()
                finally:
                    job_ctx_patch.__exit__(None, None, None)

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    @patch("noveum_trace.get_client")
    @patch(
        "noveum_trace.integrations.livekit.livekit_session.asyncio.sleep",
        new_callable=AsyncMock,
    )
    @pytest.mark.asyncio
    async def test_wrapped_start_when_trace_creation_fails(
        self,
        mock_sleep: AsyncMock,
        mock_get_client: Mock,
        mock_session: Mock,
        mock_client: Mock,
    ) -> None:
        """Test wrapped_start when trace creation fails."""
        manager = _LiveKitTracingManager(session=mock_session)
        manager._wrap_start_method()

        mock_agent = Mock()
        mock_client.start_trace.side_effect = Exception("Trace creation error")
        mock_get_client.return_value = mock_client

        manager._original_start = AsyncMock(return_value=None)

        # Should fallback to original start
        await manager.session.start(mock_agent)

        # record=True is automatically added by default
        manager._original_start.assert_called_once_with(mock_agent, record=True)

    @pytest.mark.asyncio
    async def test_wrapped_start_error_handling(
        self, mock_session: Mock, mock_client: Mock
    ) -> None:
        """Test wrapped_start error handling and fallback."""
        mock_trace = Mock()
        mock_client.start_trace.return_value = mock_trace

        with patch(
            "noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True
        ):
            manager = _LiveKitTracingManager(session=mock_session)
            manager._wrap_start_method()

            # Configure mock agent properly
            mock_agent = Mock(spec=[])
            mock_agent.label = "TestAgent"
            mock_agent.tools = []
            mock_agent.instructions = None

            with patch(
                "noveum_trace.integrations.livekit.livekit_session.set_current_trace"
            ):
                with patch(
                    "noveum_trace.integrations.livekit.livekit_session.asyncio.sleep",
                    new_callable=AsyncMock,
                ):
                    with patch("noveum_trace.get_client", return_value=mock_client):
                        manager._original_start = AsyncMock(
                            side_effect=RuntimeError("Start error")
                        )

                        # Should handle error and end trace
                        with pytest.raises(RuntimeError, match="Start error"):
                            await manager.session.start(mock_agent)

            mock_client.finish_trace.assert_called_once()


GEMINI = Mock(model_name="gemini-3.8-flash", model_provider="google")


@pytest.mark.skipif(
    not LIVEKIT_SESSION_AVAILABLE, reason="LiveKit session not available"
)
class TestBuildLLMMetrics:
    """Test token attributes derived from metrics_collected LLM metrics."""

    @staticmethod
    def _metrics(**kwargs: Any) -> Mock:
        metrics = Mock(spec=[])
        for key, value in kwargs.items():
            setattr(metrics, key, value)
        return metrics

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_reasoning_tokens_derived_from_total(self, mock_session: Mock) -> None:
        """Gemini-style metrics: thoughts are only visible inside total_tokens."""
        manager = _LiveKitTracingManager(session=mock_session)
        metrics = self._metrics(
            prompt_tokens=18, completion_tokens=18, total_tokens=162, metadata=GEMINI
        )

        result = manager._build_llm_metrics(metrics)

        assert result["llm.input_tokens"] == 18
        assert result["llm.output_tokens"] == 18
        assert result["llm.total_tokens"] == 162
        assert result["llm.reasoning_tokens"] == 126

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_model_falls_back_to_the_session_llm_without_metadata(
        self, mock_session: Mock
    ) -> None:
        """livekit-agents before 1.2.12: no metadata, so the session's LLM names the model."""
        mock_session.llm = Mock(model="gemini-3.8-flash", provider="google")
        manager = _LiveKitTracingManager(session=mock_session)
        metrics = self._metrics(
            prompt_tokens=18, completion_tokens=18, total_tokens=162
        )

        result = manager._build_llm_metrics(metrics)

        assert result["llm.model"] == "gemini-3.8-flash"
        assert result["llm.provider"] == "google"
        assert result["llm.reasoning_tokens"] == 126

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_model_falls_back_to_the_running_agents_own_llm(
        self, mock_session: Mock
    ) -> None:
        """LiveKit runs Agent(llm=...) over the session's LLM, so that one names the model."""
        mock_session.llm = Mock(model="gpt-4o-mini", provider="api.openai.com")
        mock_session.current_agent = Mock(
            llm=Mock(model="gemini-3.8-flash", provider="google")
        )
        manager = _LiveKitTracingManager(session=mock_session)
        metrics = self._metrics(
            prompt_tokens=18, completion_tokens=18, total_tokens=162
        )

        result = manager._build_llm_metrics(metrics)

        assert result["llm.model"] == "gemini-3.8-flash"
        assert result["llm.provider"] == "google"
        assert result["llm.reasoning_tokens"] == 126

    @pytest.mark.parametrize(
        "provider, reasoning", [("Gemini", None), ("Vertex AI", 10000)]
    )
    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_metrics_pass_their_model_and_provider_to_the_tool_check(
        self,
        mock_session: Mock,
        gemini_tools: Any,
        gemini_plugin: Any,
        provider: str,
        reasoning: Any,
    ) -> None:
        """Gemini 3 on the Gemini API gets both kinds of tool; Vertex AI drops built-ins."""
        gemini_plugin("1.8.9")
        mock_session.tools = [gemini_tools.end_call, gemini_tools.url_context()]
        mock_session.mcp_servers = None
        mock_session.current_agent = Mock(tools=[], mcp_servers=None)
        manager = _LiveKitTracingManager(session=mock_session)
        metrics = self._metrics(
            prompt_tokens=500,
            completion_tokens=300,
            total_tokens=10800,
            metadata=Mock(model_name="gemini-3-flash", model_provider=provider),
        )

        result = manager._build_llm_metrics(metrics)

        assert result.get("llm.reasoning_tokens") == reasoning

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_session_mcp_servers_count_before_an_agent_runs(
        self, mock_session: Mock, gemini_tools: Any
    ) -> None:
        """Their function tools make the plugin drop the built-in tool."""
        type(mock_session).current_agent = PropertyMock(
            side_effect=RuntimeError("VoiceAgent isn't running")
        )
        mock_session.tools = [gemini_tools.url_context()]
        mock_session.mcp_servers = [Mock()]
        manager = _LiveKitTracingManager(session=mock_session)
        metrics = self._metrics(
            prompt_tokens=500,
            completion_tokens=300,
            total_tokens=10800,
            metadata=Mock(model_name="gemini-2.0-flash", model_provider="Gemini"),
        )

        result = manager._build_llm_metrics(metrics)

        assert result["llm.reasoning_tokens"] == 10000

    @pytest.mark.parametrize("agent_model", ["unknown", ""])
    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_agent_llm_without_a_model_name_falls_back_to_the_session_llm(
        self, mock_session: Mock, agent_model: str
    ) -> None:
        """A FallbackAdapter reports LiveKit's placeholder model, "unknown"."""
        mock_session.llm = Mock(model="gemini-3.8-flash", provider="google")
        mock_session.current_agent = Mock(llm=Mock(model=agent_model, provider=None))
        manager = _LiveKitTracingManager(session=mock_session)
        metrics = self._metrics(
            prompt_tokens=18, completion_tokens=18, total_tokens=162
        )

        result = manager._build_llm_metrics(metrics)

        assert result["llm.model"] == "gemini-3.8-flash"
        assert result["llm.provider"] == "google"

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_model_falls_back_to_the_session_llm_when_no_agent_runs(
        self, mock_session: Mock
    ) -> None:
        """current_agent raises before the session starts; the session's LLM is used."""
        type(mock_session).current_agent = PropertyMock(
            side_effect=RuntimeError("VoiceAgent isn't running")
        )
        mock_session.llm = Mock(model="gemini-3.8-flash", provider="google")
        manager = _LiveKitTracingManager(session=mock_session)
        metrics = self._metrics(
            prompt_tokens=18, completion_tokens=18, total_tokens=162
        )

        result = manager._build_llm_metrics(metrics)

        assert result["llm.model"] == "gemini-3.8-flash"

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_no_model_anywhere_records_no_reasoning(self, mock_session: Mock) -> None:
        """A Mock LLM has no string model name, so the derivation stays off."""
        manager = _LiveKitTracingManager(session=mock_session)
        metrics = self._metrics(
            prompt_tokens=18, completion_tokens=18, total_tokens=162
        )

        result = manager._build_llm_metrics(metrics)

        assert "llm.model" not in result
        assert "llm.reasoning_tokens" not in result

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_gemini_reasoning_zero_when_total_matches(self, mock_session: Mock) -> None:
        """Gemini with thinking off: total equals prompt plus completion."""
        manager = _LiveKitTracingManager(session=mock_session)
        metrics = self._metrics(
            prompt_tokens=20, completion_tokens=10, total_tokens=30, metadata=GEMINI
        )

        result = manager._build_llm_metrics(metrics)

        assert result["llm.total_tokens"] == 30
        assert result["llm.reasoning_tokens"] == 0

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_no_derived_reasoning_for_other_providers(self, mock_session: Mock) -> None:
        """A non-Gemini total can hold cache or tool tokens, so nothing is derived."""
        manager = _LiveKitTracingManager(session=mock_session)
        metrics = self._metrics(
            prompt_tokens=4,
            completion_tokens=120,
            total_tokens=1224,
            metadata=Mock(model_name="claude-sonnet", model_provider="aws"),
        )

        result = manager._build_llm_metrics(metrics)

        assert "llm.reasoning_tokens" not in result

    @pytest.mark.parametrize(
        "session_tools, agent_tools, mcp_servers, reasoning",
        [
            pytest.param(
                lambda t: [t.url_context()], lambda t: [], None, None, id="session"
            ),
            pytest.param(
                lambda t: [], lambda t: [t.url_context()], None, None, id="agent"
            ),
            pytest.param(
                lambda t: [t.end_call],
                lambda t: [t.url_context()],
                None,
                10000,
                id="function tool on the session, built-in on the agent",
            ),
            pytest.param(
                lambda t: [],
                lambda t: [t.url_context()],
                [Mock()],
                10000,
                id="agent's MCP server adds function tools",
            ),
            pytest.param(
                lambda t: [],
                lambda t: [t.url_context()],
                "not given",
                10000,
                id="agent inherits the session's MCP server",
            ),
            pytest.param(
                lambda t: [],
                lambda t: [t.url_context()],
                None,
                None,
                id="agent opts out of the session's MCP server",
            ),
        ],
    )
    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_reasoning_follows_the_tools_gemini_receives(
        self,
        mock_session: Mock,
        gemini_tools: Any,
        session_tools: Any,
        agent_tools: Any,
        mcp_servers: Any,
        reasoning: Any,
    ) -> None:
        """Built-in tool results are in Gemini's total too, when the tool is sent."""
        mock_session.tools = session_tools(gemini_tools)
        inherits_or_opts_out = mcp_servers in ("not given", None)
        mock_session.mcp_servers = [Mock()] if inherits_or_opts_out else None
        mock_session.current_agent = Mock(
            tools=agent_tools(gemini_tools),
            mcp_servers=object() if mcp_servers == "not given" else mcp_servers,
        )
        manager = _LiveKitTracingManager(session=mock_session)
        metrics = self._metrics(
            prompt_tokens=500,
            completion_tokens=300,
            total_tokens=10800,
            metadata=Mock(model_name="gemini-2.0-flash", model_provider="Gemini"),
        )

        result = manager._build_llm_metrics(metrics)

        expected = estimate_cost(
            "gemini-2.0-flash",
            input_tokens=500,
            output_tokens=300 + (reasoning or 0),
        )
        assert result.get("llm.reasoning_tokens") == reasoning
        assert result["llm.cost.output"] == expected["output_cost"]

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_no_reasoning_tokens_when_total_absent(self, mock_session: Mock) -> None:
        """No total or reasoning attribute when the metrics lack total_tokens."""
        manager = _LiveKitTracingManager(session=mock_session)
        metrics = self._metrics(prompt_tokens=18, completion_tokens=18, metadata=GEMINI)

        result = manager._build_llm_metrics(metrics)

        assert result["llm.input_tokens"] == 18
        assert result["llm.output_tokens"] == 18
        assert "llm.total_tokens" not in result
        assert "llm.reasoning_tokens" not in result

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_no_derived_reasoning_when_prompt_missing(self, mock_session: Mock) -> None:
        """A missing prompt count is not read as zero."""
        manager = _LiveKitTracingManager(session=mock_session)
        metrics = self._metrics(
            prompt_tokens=None, completion_tokens=40, total_tokens=4040, metadata=GEMINI
        )

        result = manager._build_llm_metrics(metrics)

        assert "llm.reasoning_tokens" not in result

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_non_numeric_counts_do_not_raise(self, mock_session: Mock) -> None:
        """Malformed counts leave reasoning out instead of dropping the metrics."""
        manager = _LiveKitTracingManager(session=mock_session)
        metrics = self._metrics(
            prompt_tokens="18",
            completion_tokens="18",
            total_tokens="162",
            metadata=GEMINI,
        )

        result = manager._build_llm_metrics(metrics)

        assert "llm.reasoning_tokens" not in result

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_native_reasoning_tokens_preferred(self, mock_session: Mock) -> None:
        """Newer plugins: completion includes thoughts, reasoning_tokens carries them."""
        manager = _LiveKitTracingManager(session=mock_session)
        metrics = self._metrics(
            prompt_tokens=18,
            completion_tokens=144,
            total_tokens=162,
            reasoning_tokens=126,
        )

        result = manager._build_llm_metrics(metrics)

        assert result["llm.output_tokens"] == 144
        assert result["llm.reasoning_tokens"] == 126

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_float_native_reasoning_accepted(self, mock_session: Mock) -> None:
        """A native count that arrives as a float is still used."""
        manager = _LiveKitTracingManager(session=mock_session)
        metrics = self._metrics(
            prompt_tokens=18,
            completion_tokens=144,
            total_tokens=162,
            reasoning_tokens=126.0,
            metadata=GEMINI,
        )

        result = manager._build_llm_metrics(metrics)

        assert result["llm.reasoning_tokens"] == 126

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_zero_native_reasoning_falls_back_to_difference(
        self, mock_session: Mock
    ) -> None:
        """On Gemini, a reasoning_tokens field left at 0 does not hide thoughts."""
        manager = _LiveKitTracingManager(session=mock_session)
        metrics = self._metrics(
            prompt_tokens=18,
            completion_tokens=18,
            total_tokens=162,
            reasoning_tokens=0,
            metadata=GEMINI,
        )

        result = manager._build_llm_metrics(metrics)

        assert result["llm.reasoning_tokens"] == 126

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
    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_cost_estimate_bills_reasoning_once(
        self,
        mock_session: Mock,
        provider: str,
        usage: dict[str, Any],
        expected_output: int,
    ) -> None:
        """Reasoning outside completion is added to output for cost, once."""
        manager = _LiveKitTracingManager(session=mock_session)
        metrics = self._metrics(
            prompt_tokens=18,
            metadata=Mock(model_name="some-model", model_provider=provider),
            **usage,
        )

        with patch(
            "noveum_trace.utils.llm_utils.estimate_cost",
            return_value={"input_cost": 0, "output_cost": 0, "total_cost": 0},
        ) as estimate:
            manager._build_llm_metrics(metrics)

        assert estimate.call_args.kwargs["output_tokens"] == expected_output
        assert estimate.call_args.kwargs["input_tokens"] == 18

    @patch("noveum_trace.integrations.livekit.livekit_session.LIVEKIT_AVAILABLE", True)
    def test_merge_sums_reasoning_tokens(self, mock_session: Mock) -> None:
        """A speech with a tool call keeps reasoning from every request."""
        manager = _LiveKitTracingManager(session=mock_session)
        first = manager._build_llm_metrics(
            self._metrics(
                prompt_tokens=18, completion_tokens=10, total_tokens=78, metadata=GEMINI
            )
        )
        second = manager._build_llm_metrics(
            self._metrics(
                prompt_tokens=40, completion_tokens=20, total_tokens=90, metadata=GEMINI
            )
        )

        merged = manager._merge_llm_metrics(first, second)

        assert merged["llm.input_tokens"] == 58
        assert merged["llm.output_tokens"] == 30
        assert merged["llm.total_tokens"] == 168
        assert merged["llm.reasoning_tokens"] == 80
