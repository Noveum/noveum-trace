"""
Utility functions for LiveKit STT/TTS integration.

This module provides helper functions for audio handling, file management,
and context extraction for LiveKit integration with noveum-trace.
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import logging
import sys
import time
from collections.abc import Iterator
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from noveum_trace.core.context import get_current_span, get_current_trace
from noveum_trace.core.span import SpanStatus
from noveum_trace.integrations.livekit.livekit_constants import (
    AUDIO_DURATION_MS_DEFAULT_VALUE,
    MAX_CONVERSATION_HISTORY,
    MAX_PENDING_FUNCTION_CALLS,
    MAX_PENDING_FUNCTION_OUTPUTS,
    REASONING_IN_TOTAL_PROVIDERS,
    STT_CONFIDENCE_DEFAULT_VALUE,
    STT_END_TIME_DEFAULT_VALUE,
    STT_IS_PRIMARY_SPEAKER_DEFAULT_VALUE,
    STT_LANGUAGE_DEFAULT_VALUE,
    STT_SPEAKER_ID_DEFAULT_VALUE,
    STT_START_TIME_DEFAULT_VALUE,
    STT_TRANSCRIPT_DEFAULT_VALUE,
    SYSTEM_PROMPT_CHECK_INTERVAL_SECONDS,
    SYSTEM_PROMPT_MAX_WAIT_SECONDS,
    TTS_DELTA_TEXT_DEFAULT_VALUE,
    TTS_INPUT_TEXT_DEFAULT_VALUE,
    TTS_NUM_CHANNELS_DEFAULT_VALUE,
    TTS_REQUEST_ID_DEFAULT_VALUE,
    TTS_SAMPLE_RATE_DEFAULT_VALUE,
    TTS_SEGMENT_ID_DEFAULT_VALUE,
)

if TYPE_CHECKING:
    from livekit.agents.utils import AudioBuffer

logger = logging.getLogger(__name__)

try:
    from livekit import rtc
    from livekit.agents.utils import AudioBuffer

    LIVEKIT_AVAILABLE = True
except ImportError as e:
    LIVEKIT_AVAILABLE = False
    logger.debug(
        "LiveKit is not importable. LiveKit utility functions will not work properly. "
        "Install it with: pip install livekit livekit-agents",
        exc_info=e,
    )
    # Define a dummy type for when LiveKit is not available
    AudioBuffer = Any


def create_constants_metadata() -> dict[str, Any]:
    """
    Create metadata dictionary containing all LiveKit constants as defaults.

    Returns:
        Dictionary with structure: {"config": {"defaults": {...all constants...}}}
    """
    return {
        "config": {
            "defaults": {
                # STT constants
                "STT_TRANSCRIPT_DEFAULT_VALUE": STT_TRANSCRIPT_DEFAULT_VALUE,
                "STT_CONFIDENCE_DEFAULT_VALUE": STT_CONFIDENCE_DEFAULT_VALUE,
                "STT_LANGUAGE_DEFAULT_VALUE": STT_LANGUAGE_DEFAULT_VALUE,
                "STT_START_TIME_DEFAULT_VALUE": STT_START_TIME_DEFAULT_VALUE,
                "STT_END_TIME_DEFAULT_VALUE": STT_END_TIME_DEFAULT_VALUE,
                "STT_SPEAKER_ID_DEFAULT_VALUE": STT_SPEAKER_ID_DEFAULT_VALUE,
                "STT_IS_PRIMARY_SPEAKER_DEFAULT_VALUE": STT_IS_PRIMARY_SPEAKER_DEFAULT_VALUE,
                # TTS constants
                "TTS_INPUT_TEXT_DEFAULT_VALUE": TTS_INPUT_TEXT_DEFAULT_VALUE,
                "TTS_SEGMENT_ID_DEFAULT_VALUE": TTS_SEGMENT_ID_DEFAULT_VALUE,
                "TTS_REQUEST_ID_DEFAULT_VALUE": TTS_REQUEST_ID_DEFAULT_VALUE,
                "TTS_DELTA_TEXT_DEFAULT_VALUE": TTS_DELTA_TEXT_DEFAULT_VALUE,
                "TTS_SAMPLE_RATE_DEFAULT_VALUE": TTS_SAMPLE_RATE_DEFAULT_VALUE,
                "TTS_NUM_CHANNELS_DEFAULT_VALUE": TTS_NUM_CHANNELS_DEFAULT_VALUE,
                # Audio duration constants
                "AUDIO_DURATION_MS_DEFAULT_VALUE": AUDIO_DURATION_MS_DEFAULT_VALUE,
                # System prompt timing constants
                "SYSTEM_PROMPT_MAX_WAIT_SECONDS": SYSTEM_PROMPT_MAX_WAIT_SECONDS,
                "SYSTEM_PROMPT_CHECK_INTERVAL_SECONDS": SYSTEM_PROMPT_CHECK_INTERVAL_SECONDS,
                # Buffer size limits (memory/attribute caps)
                "MAX_CONVERSATION_HISTORY": MAX_CONVERSATION_HISTORY,
                "MAX_PENDING_FUNCTION_CALLS": MAX_PENDING_FUNCTION_CALLS,
                "MAX_PENDING_FUNCTION_OUTPUTS": MAX_PENDING_FUNCTION_OUTPUTS,
            }
        }
    }


def save_audio_frames(frames: list[Any], output_path: Path) -> None:
    """
    Combine audio frames and save as WAV file.

    Args:
        frames: List of rtc.AudioFrame objects
        output_path: Path where the WAV file will be saved

    Raises:
        IOError: If file cannot be written
    """
    if not LIVEKIT_AVAILABLE:
        logger.error(
            "Cannot save audio frames: LiveKit is not available. "
            "Install it with: pip install livekit"
        )
        return

    if not frames:
        # Create empty WAV file for empty frames
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"")
        return

    # Combine frames using LiveKit's utility
    combined = rtc.combine_audio_frames(frames)

    # Convert to WAV bytes
    wav_bytes = combined.to_wav_bytes()

    # Ensure directory exists
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Write to file
    output_path.write_bytes(wav_bytes)


def audio_buffer_frames(buffer: AudioBuffer) -> list[Any]:
    """
    Return the frames of an AudioBuffer as a list.

    LiveKit's AudioBuffer is either a list of AudioFrame objects or a single
    AudioFrame. Non-streaming STT providers (for example OpenAI) receive the
    single-frame form, which is not iterable.

    Args:
        buffer: AudioBuffer as passed to STT recognize

    Returns:
        List of audio frames
    """
    if isinstance(buffer, list):
        return buffer
    return [buffer]


def save_audio_buffer(buffer: AudioBuffer, output_path: Path) -> None:
    """
    Save AudioBuffer (list of frames) as WAV file.

    Args:
        buffer: AudioBuffer containing audio frames
        output_path: Path where the WAV file will be saved

    Raises:
        ImportError: If livekit package is not installed
        IOError: If file cannot be written
    """
    save_audio_frames(audio_buffer_frames(buffer), output_path)


def calculate_audio_duration_ms(frames: list[Any]) -> float:
    """
    Calculate total duration of audio frames in milliseconds.

    Args:
        frames: List of rtc.AudioFrame objects

    Returns:
        Total duration in milliseconds
    """
    if not frames:
        return AUDIO_DURATION_MS_DEFAULT_VALUE

    total_duration_sec = sum(frame.duration for frame in frames)
    return total_duration_sec * 1000.0


def upload_audio_frames(
    frames: list[Any],
    audio_uuid: str,
    audio_type: str,
    trace_id: str,
    span_id: str,
) -> bool:
    """
    Upload audio frames to Noveum platform.

    This utility function handles the complete audio upload workflow:
    - Converts audio frames to WAV bytes
    - Gets the current client
    - Calculates audio duration
    - Uploads audio with metadata

    Args:
        frames: List of rtc.AudioFrame objects
        audio_uuid: Unique identifier for the audio file
        audio_type: Type of audio ('stt' or 'tts')
        trace_id: Trace ID to associate audio with
        span_id: Span ID to associate audio with

    Returns:
        True if upload was successful, False otherwise
    """
    try:
        if not LIVEKIT_AVAILABLE:
            logger.debug("LiveKit not available, skipping audio upload")
            return False

        if not frames:
            logger.debug("No frames to upload")
            return False

        # Convert frames to WAV bytes
        combined = rtc.combine_audio_frames(frames)
        audio_bytes = combined.to_wav_bytes()

        # Get client
        from noveum_trace import get_client

        client = get_client()
        if not client:
            logger.info("No client available, skipping audio upload")
            return False

        # Calculate duration
        duration_ms = calculate_audio_duration_ms(frames)

        # Prepare metadata
        metadata = {
            "duration_ms": duration_ms,
            "format": "wav",
            "type": audio_type,
        }

        # Export audio (non-blocking, queued)
        client.export_audio(
            audio_data=audio_bytes,
            trace_id=trace_id,
            span_id=span_id,
            audio_uuid=audio_uuid,
            metadata=metadata,
        )

        logger.debug(f"Queued audio upload: {audio_uuid}")
        return True

    except Exception as e:  # noqa: S110 - broad exception for graceful degradation
        logger.warning(f"Failed to export audio {audio_uuid}: {e}", exc_info=True)
        return False


def upload_audio_file(
    file_path: Path,
    audio_uuid: str,
    audio_type: str,
    trace_id: str,
    span_id: str,
    content_type: str = "audio/ogg",
) -> bool:
    """
    Upload an audio file to Noveum platform.

    This utility function handles uploading pre-recorded audio files
    (e.g., from LiveKit's RecorderIO which saves as OGG/Opus).

    Args:
        file_path: Path to the audio file
        audio_uuid: Unique identifier for the audio file
        audio_type: Type of audio ('conversation', 'stt', 'tts')
        trace_id: Trace ID to associate audio with
        span_id: Span ID to associate audio with
        content_type: MIME type of the audio file (default: "audio/ogg")

    Returns:
        True if upload was successful, False otherwise
    """
    try:
        if not file_path.exists():
            logger.warning(f"Audio file not found: {file_path}")
            return False

        # Read the audio file
        audio_bytes = file_path.read_bytes()
        if not audio_bytes:
            logger.warning(f"Audio file is empty: {file_path}")
            return False

        # Get client
        from noveum_trace import get_client

        client = get_client()
        if not client:
            logger.info("No client available, skipping audio upload")
            return False

        # Get file format from extension
        file_format = file_path.suffix.lstrip(".") or "ogg"

        # Prepare metadata
        metadata = {
            "format": file_format,
            "type": audio_type,
            "content_type": content_type,
            "file_size_bytes": len(audio_bytes),
        }

        # Export audio (non-blocking, queued)
        client.export_audio(
            audio_data=audio_bytes,
            trace_id=trace_id,
            span_id=span_id,
            audio_uuid=audio_uuid,
            metadata=metadata,
        )

        logger.debug(f"Queued audio file upload: {audio_uuid} ({file_path.name})")
        return True

    except Exception as e:
        logger.warning(f"Failed to upload audio file {audio_uuid}: {e}", exc_info=True)
        return False


def get_conversation_history_from_session(session: Any) -> dict[str, Any]:
    """
    Extract conversation history from a LiveKit AgentSession.

    Uses LiveKit's built-in ChatContext (session.history) which already
    tracks all messages, function calls, and function outputs.

    Args:
        session: LiveKit AgentSession instance

    Returns:
        Dictionary with conversation history in serializable format
    """
    try:
        # Access LiveKit's built-in conversation history
        if not hasattr(session, "history"):
            logger.debug("Session does not have 'history' attribute")
            return {}

        chat_ctx = session.history
        if chat_ctx is None:
            return {}

        # Use LiveKit's built-in to_dict() method for serialization
        if hasattr(chat_ctx, "to_dict"):
            return chat_ctx.to_dict()

        # Fallback: manually extract items
        if hasattr(chat_ctx, "items"):
            items = []
            for item in chat_ctx.items:
                if hasattr(item, "model_dump"):
                    items.append(item.model_dump(mode="json", exclude_none=True))
                elif hasattr(item, "dict"):
                    items.append(item.dict())
                else:
                    items.append(str(item))
            return {"items": items}

        return {}

    except Exception as e:
        logger.warning(f"Failed to extract conversation history: {e}", exc_info=True)
        return {}


def get_recorder_audio_path(session: Any) -> Optional[Path]:
    """
    Get the audio recording path from a LiveKit AgentSession's RecorderIO.

    LiveKit's RecorderIO automatically records the full conversation as a
    stereo OGG/Opus file (left channel = user, right channel = agent).

    Args:
        session: LiveKit AgentSession instance

    Returns:
        Path to the recorded audio file, or None if not available
    """
    try:
        # NOTE: Intentionally accessing LiveKit's private attribute session._recorder_io
        # because LiveKit does not expose a public API for accessing RecorderIO.
        # This creates a coupling risk: future LiveKit SDK changes may require updates
        # to this code. The implementation mitigates this with defensive coding:
        # getattr() with None defaults, null checks, exception handling, and file
        # existence validation (see below).
        recorder = getattr(session, "_recorder_io", None)
        if recorder is None:
            logger.debug("Session does not have '_recorder_io' attribute")
            return None

        # Get the output path
        output_path = getattr(recorder, "output_path", None)
        if output_path is None:
            logger.debug("RecorderIO does not have 'output_path'")
            return None

        # Ensure it's a Path object
        if not isinstance(output_path, Path):
            output_path = Path(output_path)

        # Check if file exists
        if not output_path.exists():
            logger.debug(f"Recording file does not exist: {output_path}")
            return None

        return output_path

    except Exception as e:
        logger.warning(f"Failed to get recorder audio path: {e}", exc_info=True)
        return None


async def finalize_recorder_io(recorder_io: Any) -> None:
    """Finalize RecorderIO if it is open."""
    if recorder_io is None:
        return
    try:
        is_closed = getattr(recorder_io, "closed", False) or getattr(
            recorder_io, "_closed", False
        )
        if not is_closed and hasattr(recorder_io, "aclose"):
            await recorder_io.aclose()
    except Exception as e:
        logger.warning(
            f"Failed to finalize RecorderIO: {e}. Audio file may be incomplete.",
            exc_info=True,
        )


def resolve_recorder_audio_path(session: Any) -> Optional[Path]:
    """Resolve the recorder audio path from the session."""
    audio_path = get_recorder_audio_path(session)
    if audio_path is not None:
        return audio_path
    recorder_io = getattr(session, "_recorder_io", None)
    recorder_path = getattr(recorder_io, "output_path", None)
    if recorder_path is None:
        return None
    return recorder_path if isinstance(recorder_path, Path) else Path(recorder_path)


async def wait_for_audio_path(
    audio_path: Optional[Path],
    max_wait_seconds: float = 5.0,
    poll_interval: float = 0.2,
) -> bool:
    """Wait until the audio file is present and non-empty."""
    if audio_path is None:
        return False
    max_attempts = int(max_wait_seconds / poll_interval) if poll_interval > 0 else 1
    for _ in range(max_attempts):
        if audio_path.exists() and audio_path.stat().st_size > 0:
            return True
        await asyncio.sleep(poll_interval)
    return audio_path.exists() and audio_path.stat().st_size > 0


def get_session_system_prompt(session: Any) -> Optional[str]:
    """Return the system prompt if available on the session."""
    try:
        if hasattr(session, "agent_activity"):
            agent_activity = session.agent_activity
            if agent_activity and hasattr(agent_activity, "_agent"):
                agent = agent_activity._agent
                if hasattr(agent, "instructions") and agent.instructions:
                    return agent.instructions
                if hasattr(agent, "_instructions") and agent._instructions:
                    return agent._instructions
    except Exception:
        return None
    return None


def ensure_audio_directory(session_id: str, base_dir: Optional[Path] = None) -> Path:
    """
    Ensure audio storage directory exists for a session.

    Args:
        session_id: Session identifier
        base_dir: Base directory for audio files (defaults to 'audio_files' in current dir)

    Returns:
        Path to the session's audio directory
    """
    if base_dir is None:
        base_dir = Path("audio_files")

    audio_dir = base_dir / session_id
    audio_dir.mkdir(parents=True, exist_ok=True)
    return audio_dir


def generate_audio_filename(
    prefix: str, counter: int, timestamp: Optional[int] = None
) -> str:
    """
    Generate a standardized audio filename.

    Args:
        prefix: File prefix (e.g., 'stt' or 'tts')
        counter: Sequence counter
        timestamp: Timestamp in milliseconds (defaults to current time)

    Returns:
        Formatted filename like 'stt_0001_1732386400000.wav'
    """
    if timestamp is None:
        timestamp = int(time.time() * 1000)

    return f"{prefix}_{counter:04d}_{timestamp}.wav"


def _is_mock_object(obj: Any) -> bool:
    """Check if an object is a mock object."""
    obj_str = str(obj)
    return (
        "<Mock" in obj_str
        or "<MagicMock" in obj_str
        or "<AsyncMock" in obj_str
        or obj_str.startswith("mock.")
    )


async def _safe_str(obj: Any, default: str = "unknown") -> str:
    """
    Safely convert an object to string, filtering out mocks and handling coroutines.

    Supports both sync properties (old LiveKit SDK) and async properties (new LiveKit SDK v2+).

    Args:
        obj: Object to convert (can be a coroutine or regular value)
        default: Default value if object is mock or None

    Returns:
        String representation or default
    """
    if obj is None:
        return default

    # Handle coroutines (async properties from LiveKit SDK v2+)
    # Await them to get the actual value
    if inspect.iscoroutine(obj):
        obj = await obj

    str_val = str(obj)
    if _is_mock_object(obj):
        return default

    return str_val


async def extract_job_context(ctx: Any) -> dict[str, Any]:
    """
    Extract serializable fields from LiveKit JobContext.

    Filters out mock objects to prevent "<Mock object>" strings in traces.
    Handles both sync properties (old LiveKit SDK) and async properties (new LiveKit SDK v2+).

    Args:
        ctx: LiveKit JobContext or similar object

    Returns:
        Dictionary of serializable context fields
    """
    context: dict[str, Any] = {}

    # Job info
    if hasattr(ctx, "job") and ctx.job and not _is_mock_object(ctx.job):
        if hasattr(ctx.job, "id"):
            job_id = await _safe_str(ctx.job.id)
            if job_id != "unknown":
                context["job_id"] = job_id

        if (
            hasattr(ctx.job, "room")
            and ctx.job.room
            and not _is_mock_object(ctx.job.room)
        ):
            if hasattr(ctx.job.room, "sid"):
                room_sid = await _safe_str(ctx.job.room.sid)
                if room_sid != "unknown":
                    context["job_room_sid"] = room_sid
            if hasattr(ctx.job.room, "name"):
                room_name = await _safe_str(ctx.job.room.name)
                if room_name != "unknown":
                    context["job_room_name"] = room_name

    # Room info
    if hasattr(ctx, "room") and ctx.room and not _is_mock_object(ctx.room):
        if hasattr(ctx.room, "name"):
            room_name = await _safe_str(ctx.room.name)
            if room_name != "unknown":
                context["room_name"] = room_name
        if hasattr(ctx.room, "sid"):
            room_sid = await _safe_str(ctx.room.sid)
            if room_sid != "unknown":
                context["room_sid"] = room_sid

    # Agent info
    if hasattr(ctx, "agent") and ctx.agent and not _is_mock_object(ctx.agent):
        if hasattr(ctx.agent, "id"):
            agent_id = await _safe_str(ctx.agent.id)
            if agent_id != "unknown":
                context["agent_id"] = agent_id

    # Worker info
    if hasattr(ctx, "worker_id") and not _is_mock_object(ctx.worker_id):
        worker_id = await _safe_str(ctx.worker_id)
        if worker_id != "unknown":
            context["worker_id"] = worker_id

    # Participant info
    if (
        hasattr(ctx, "participant")
        and ctx.participant
        and not _is_mock_object(ctx.participant)
    ):
        if hasattr(ctx.participant, "identity"):
            identity = await _safe_str(ctx.participant.identity)
            if identity != "unknown":
                context["participant_identity"] = identity
        if hasattr(ctx.participant, "sid"):
            sid = await _safe_str(ctx.participant.sid)
            if sid != "unknown":
                context["participant_sid"] = sid

    return context


def create_span_attributes(
    provider: str,
    model: str,
    operation_type: str,
    audio_uuid: str,
    audio_duration_ms: float,
    job_context: dict[str, Any],
    **extra_attributes: Any,
) -> dict[str, Any]:
    """
    Create standardized span attributes for STT/TTS operations.

    Args:
        provider: Provider name (e.g., 'deepgram', 'cartesia')
        model: Model identifier
        operation_type: 'stt' or 'tts'
        audio_uuid: UUID of the audio file
        audio_duration_ms: Audio duration in milliseconds
        job_context: Job context dictionary
        **extra_attributes: Additional operation-specific attributes

    Returns:
        Dictionary of span attributes
    """
    attributes = {
        f"{operation_type}.provider": provider,
        f"{operation_type}.model": model,
        f"{operation_type}.audio_uuid": audio_uuid,
        f"{operation_type}.audio_duration_ms": audio_duration_ms,
    }

    # Add job context with 'job.' prefix
    for key, value in job_context.items():
        # If key already has 'job.' prefix with dot, use as-is
        if key.startswith("job."):
            attributes[key] = value
        # If key has 'job_' prefix with underscore, convert to 'job.'
        elif key.startswith("job_"):
            attributes[f"job.{key[4:]}"] = value
        # Otherwise, add 'job.' prefix
        else:
            attributes[f"job.{key}"] = value

    # Add constants metadata
    constants_metadata = create_constants_metadata()
    attributes["metadata"] = constants_metadata

    # Add extra attributes
    attributes.update(extra_attributes)

    return attributes


def _serialize_event_data(event: Any, prefix: str = "") -> dict[str, Any]:
    """
    Serialize event data to a dictionary for span attributes.

    Handles Pydantic models, dataclasses, and nested objects recursively.

    Args:
        event: Event object to serialize
        prefix: Optional prefix for attribute keys

    Returns:
        Dictionary of serialized attributes
    """
    if event is None:
        return {}

    result: dict[str, Any] = {}

    try:
        # Handle Pydantic models (v2 uses model_dump, v1 uses dict)
        if hasattr(event, "model_dump"):
            data = event.model_dump()
        elif hasattr(event, "dict"):
            data = event.dict()
        # Handle dataclasses
        elif is_dataclass(event) and not isinstance(event, type):
            # Type guard: is_dataclass ensures event is a dataclass instance, not a class
            data = asdict(event)
        # Handle objects with __dict__
        elif hasattr(event, "__dict__"):
            data = {k: v for k, v in event.__dict__.items() if not k.startswith("_")}
        # Handle dictionaries
        elif isinstance(event, dict):
            data = event
        else:
            # Fallback: try to convert to string
            return {prefix: str(event)} if prefix else {"value": str(event)}

        # Recursively serialize nested structures
        for key, value in data.items():
            # Skip excluded fields (Pydantic models may have exclude in model_dump)
            if value is None:
                continue

            attr_key = f"{prefix}.{key}" if prefix else key

            # Handle nested objects
            if isinstance(value, (dict, list, tuple)):
                serialized = _serialize_value(value, attr_key)
                if isinstance(serialized, dict):
                    result.update(serialized)
                else:
                    result[attr_key] = serialized
            elif isinstance(value, (str, int, float, bool)):
                result[attr_key] = value
            elif (
                is_dataclass(value)
                or hasattr(value, "model_dump")
                or hasattr(value, "dict")
            ):
                # Recursively serialize nested objects
                nested = _serialize_event_data(value, attr_key)
                result.update(nested)
            elif hasattr(value, "__dict__"):
                nested = _serialize_event_data(value, attr_key)
                result.update(nested)
            else:
                # Convert to string as fallback
                result[attr_key] = str(value)

    except Exception as e:
        logger.warning(f"Failed to serialize event data: {e}")
        result[prefix or "event"] = str(event)

    return result


def _serialize_value(value: Any, prefix: str = "") -> Any:
    """
    Serialize a value (handles lists, tuples, dicts recursively).

    Args:
        value: Value to serialize
        prefix: Optional prefix for keys

    Returns:
        Serialized value
    """
    if value is None:
        return None
    elif isinstance(value, (str, int, float, bool)):
        return value
    elif isinstance(value, dict):
        result = {}
        for k, v in value.items():
            key = f"{prefix}.{k}" if prefix else k
            serialized = _serialize_value(v, key)
            if isinstance(serialized, dict):
                result.update(serialized)
            else:
                result[key] = serialized
        return result
    elif isinstance(value, (list, tuple)):
        # For lists/tuples, convert to indexed attributes
        result = {}
        for i, item in enumerate(value):
            key = f"{prefix}[{i}]" if prefix else f"[{i}]"
            serialized = _serialize_value(item, key)
            if isinstance(serialized, dict):
                result.update(serialized)
            else:
                result[key] = serialized
        return result
    elif is_dataclass(value) or hasattr(value, "model_dump") or hasattr(value, "dict"):
        return _serialize_event_data(value, prefix)
    elif hasattr(value, "__dict__"):
        return _serialize_event_data(value, prefix)
    else:
        return str(value)


def _serialize_chat_items(chat_items: list[Any]) -> dict[str, Any]:
    """
    Serialize chat items (messages, function calls, outputs) into span attributes.
    Flattens all items directly into attributes without nesting.

    Args:
        chat_items: List of ChatItem objects (ChatMessage, FunctionCall, FunctionCallOutput)

    Returns:
        Dictionary of serialized attributes
    """
    if not chat_items:
        return {}

    result: dict[str, Any] = {"speech.chat_items.count": len(chat_items)}

    # Collect all messages, function calls, and outputs
    messages = []
    function_calls = []
    function_outputs = []

    for item in chat_items:
        # Determine item type
        item_type = getattr(item, "type", None)
        if not item_type:
            # Try to infer from class name or attributes
            if hasattr(item, "content") and hasattr(item, "role"):
                item_type = "message"
            elif hasattr(item, "name") and hasattr(item, "arguments"):
                item_type = "function_call"
            elif hasattr(item, "name") and hasattr(item, "output"):
                item_type = "function_call_output"
            else:
                item_type = "unknown"

        if item_type == "message":
            # ChatMessage - extract text content
            text_content = None
            if hasattr(item, "text_content"):
                text_content = str(item.text_content)
            elif hasattr(item, "content"):
                content = item.content
                if isinstance(content, list):
                    text_parts = []
                    for part in content:
                        if isinstance(part, str):
                            text_parts.append(part)
                        elif hasattr(part, "text"):
                            text_parts.append(str(part.text))
                        elif isinstance(part, dict) and "text" in part:
                            text_parts.append(str(part["text"]))
                    text_content = "\n".join(text_parts) if text_parts else None
                elif isinstance(content, str):
                    text_content = content

            if text_content:
                messages.append(
                    {
                        "role": str(item.role) if hasattr(item, "role") else None,
                        "content": text_content,
                        "interrupted": (
                            bool(item.interrupted)
                            if hasattr(item, "interrupted")
                            else False
                        ),
                    }
                )

        elif item_type == "function_call":
            # FunctionCall
            function_calls.append(
                {
                    "name": str(item.name) if hasattr(item, "name") else None,
                    "arguments": (
                        str(item.arguments) if hasattr(item, "arguments") else None
                    ),
                }
            )

        elif item_type == "function_call_output":
            # FunctionCallOutput
            function_outputs.append(
                {
                    "name": str(item.name) if hasattr(item, "name") else None,
                    "output": str(item.output) if hasattr(item, "output") else None,
                    "is_error": (
                        bool(item.is_error) if hasattr(item, "is_error") else False
                    ),
                }
            )

    # Add flattened results
    if messages:
        result["speech.messages"] = messages
    if function_calls:
        result["speech.function_calls"] = function_calls
    if function_outputs:
        result["speech.function_outputs"] = function_outputs

    return result


async def update_speech_span_with_chat_items(
    speech_handle: Any,
    span: Any,
    manager: Any,
) -> None:
    """
    Wait for speech playout to complete, then update span with chat_items and LLM metrics.

    Args:
        speech_handle: SpeechHandle instance
        span: Span to update
        manager: _LiveKitTracingManager instance
    """
    speech_id = speech_handle.id

    try:
        # Wait for speech to complete (all tasks done, playout finished)
        await speech_handle.wait_for_playout()

        # Now chat_items should be fully populated
        chat_items = speech_handle.chat_items

        if chat_items:
            # Serialize chat_items
            chat_attributes = _serialize_chat_items(chat_items)

            # Directly modify span.attributes (bypassing set_attribute since span is finished)
            span.attributes.update(chat_attributes)

            logger.debug(
                f"Updated speech span {span.span_id} with {len(chat_items)} chat items"
            )

        # Merge pending LLM metrics if available
        # This handles cases where metrics_collected fires before or after speech completes
        if (
            hasattr(manager, "_pending_llm_metrics")
            and speech_id in manager._pending_llm_metrics
        ):
            llm_metrics = manager._pending_llm_metrics.pop(speech_id)
            span.attributes.update(llm_metrics)
            logger.debug(
                f"Updated speech span {span.span_id} with LLM metrics: "
                f"tokens={llm_metrics.get('llm.total_tokens')}, "
                f"model={llm_metrics.get('llm.model')}, "
                f"cost={llm_metrics.get('llm.cost.total')}"
            )

        # Remove from speech spans tracking
        if speech_id in manager._speech_spans:
            del manager._speech_spans[speech_id]

    except Exception as e:
        logger.warning(
            f"Failed to update speech span with chat_items: {e}", exc_info=True
        )
        # Still clean up tracking to prevent memory leak
        if speech_id in manager._speech_spans:
            del manager._speech_spans[speech_id]
        # Also clean up any pending LLM metrics
        if (
            hasattr(manager, "_pending_llm_metrics")
            and speech_id in manager._pending_llm_metrics
        ):
            del manager._pending_llm_metrics[speech_id]


async def _update_span_with_system_prompt(
    span: Any,
    manager: Any,
    max_wait_seconds: float = SYSTEM_PROMPT_MAX_WAIT_SECONDS,
    check_interval: float = SYSTEM_PROMPT_CHECK_INTERVAL_SECONDS,
) -> None:
    """
    Wait for agent_activity to become available, then update span with system prompt.

    Args:
        span: Span to update
        manager: _LiveKitTracingManager instance
        max_wait_seconds: Maximum time to wait for agent_activity
        check_interval: Interval between checks
    """
    try:
        start_time = asyncio.get_event_loop().time()

        # Wait for agent_activity to become available
        while True:
            elapsed = asyncio.get_event_loop().time() - start_time
            if elapsed >= max_wait_seconds:
                return

            # Check if agent_activity is available (try both property and attribute)
            agent_activity = None

            # Try property first
            if hasattr(manager.session, "agent_activity"):
                try:
                    agent_activity = manager.session.agent_activity
                except Exception as e:
                    logger.debug(
                        f"Failed to access agent_activity property: {e}", exc_info=True
                    )

            # Fallback to checking _activity attribute directly
            if not agent_activity and hasattr(manager.session, "_activity"):
                try:
                    agent_activity = manager.session._activity
                except Exception as e:
                    logger.debug(
                        f"Failed to access _activity attribute: {e}", exc_info=True
                    )

            if agent_activity:
                if hasattr(agent_activity, "_agent") and agent_activity._agent:
                    agent = agent_activity._agent

                    # Extract system prompt from agent.instructions (most reliable source)
                    system_prompt = None
                    if hasattr(agent, "instructions") and agent.instructions:
                        system_prompt = agent.instructions
                    elif hasattr(agent, "_instructions") and agent._instructions:
                        system_prompt = agent._instructions

                    if system_prompt:
                        # Directly modify span.attributes (bypassing set_attribute since span may be finished)
                        # This follows the same pattern as update_speech_span_with_chat_items
                        span.attributes["llm.system_prompt"] = system_prompt
                        return

            # Wait before next check
            await asyncio.sleep(check_interval)

    except Exception as e:
        logger.debug(f"Failed to update span with system prompt: {e}", exc_info=True)


def create_event_span(
    event_type: str, event_data: Any, manager: Optional[Any] = None
) -> Optional[Any]:
    """
    Create a span for an event with explicit parent resolution.

    Args:
        event_type: Type of event (e.g., "user_state_changed")
        event_data: Event object to serialize
        manager: Optional _LiveKitTracingManager instance for tracking parent spans

    Returns:
        The created Span instance, or None if creation failed
    """

    try:
        # Get current trace (should exist from session.start())
        trace = get_current_trace()
        if trace is None:
            logger.debug(
                f"No active trace for event {event_type}, skipping span creation"
            )
            return None

        # Get client
        from noveum_trace import get_client

        try:
            client = get_client()
        except Exception as e:
            logger.warning(f"Failed to get Noveum client: {e}")
            return None

        # Serialize event data
        attributes = _serialize_event_data(event_data, event_type)

        # Add event type as attribute
        attributes["event.type"] = event_type

        # Add constants metadata
        constants_metadata = create_constants_metadata()
        attributes["metadata"] = constants_metadata

        # For speech_created events, add conversation history and available tools
        # This makes each speech_created span a complete "dataset item" with full context
        if event_type == "speech_created" and manager:
            # Add conversation history from LiveKit's built-in ChatContext
            if hasattr(manager, "session") and manager.session:
                history_dict = get_conversation_history_from_session(manager.session)
                if history_dict:
                    items = history_dict.get("items", [])
                    # Bound to prevent oversized attributes
                    if len(items) > MAX_CONVERSATION_HISTORY:
                        items = items[-MAX_CONVERSATION_HISTORY:]
                        history_dict = {"items": items}
                    attributes["llm.conversation.message_count"] = len(items)
                    try:
                        attributes["llm.conversation.history"] = json.dumps(
                            history_dict, default=str
                        )
                    except Exception:
                        pass

            # Add available tools to span (same span as LLM call)
            if hasattr(manager, "_available_tools") and manager._available_tools:
                tool_attrs = serialize_tools_for_attributes(manager._available_tools)
                attributes.update(tool_attrs)

        # Create span name
        span_name = f"livekit.{event_type}"

        # Determine parent span ID
        # metrics_collected events should use the latest agent_state_changed span as parent
        # and should not be set as current span
        # speech_created events should also not be set as current (finished immediately)
        is_metrics_event = (
            event_type == "metrics_collected"
            or event_type == "realtime.metrics_collected"
        )
        is_speech_event = event_type == "speech_created"

        if is_metrics_event:
            # Use the latest agent_state_changed span as parent, or None if none exists yet
            if manager and manager._last_agent_state_changed_span_id:
                parent_span_id = manager._last_agent_state_changed_span_id
                use_direct_create = (
                    False  # Use client.start_span() with explicit parent
                )
            else:
                # No agent_state_changed yet, create as direct child of trace
                # Bypass client.start_span() to avoid its None fallback to context
                parent_span_id = None
                use_direct_create = True  # Use trace.create_span() directly
            set_as_current = False  # Don't set as current span
        elif is_speech_event:
            # speech_created: use context-based parent resolution
            current_span = get_current_span()
            if current_span and (
                current_span.name == "livekit.metrics_collected"
                or current_span.name == "livekit.realtime.metrics_collected"
            ):
                # Current span is metrics_collected, use latest agent_state_changed as parent
                if manager and manager._last_agent_state_changed_span_id:
                    parent_span_id = manager._last_agent_state_changed_span_id
                else:
                    parent_span_id = None
            else:
                # Use current span as parent (or None if no current span)
                parent_span_id = current_span.span_id if current_span else None
            use_direct_create = False  # Use normal client.start_span()
            # Set as current (will finish immediately anyway)
            set_as_current = True
        else:
            # For other events, check if current span is metrics_collected
            # If so, use the latest agent_state_changed span as parent
            current_span = get_current_span()
            if current_span and (
                current_span.name == "livekit.metrics_collected"
                or current_span.name == "livekit.realtime.metrics_collected"
            ):
                # Current span is metrics_collected, use latest agent_state_changed as parent
                if manager and manager._last_agent_state_changed_span_id:
                    parent_span_id = manager._last_agent_state_changed_span_id
                    use_direct_create = False
                else:
                    # No agent_state_changed yet, create as direct child of trace
                    parent_span_id = None
                    use_direct_create = True
            else:
                # Use current span as parent (or None if no current span)
                parent_span_id = current_span.span_id if current_span else None
                use_direct_create = False  # Use normal client.start_span()
            set_as_current = True  # Set as current for other events

        # Create span
        if use_direct_create:
            # Bypass client.start_span() to avoid its None fallback to context
            # Create span directly via trace
            span = trace.create_span(
                name=span_name,
                parent_span_id=None,  # Explicitly no parent
                attributes=attributes,
            )
            # Don't set as current (metrics_collected should never be current)
        else:
            # Use normal client.start_span() which handles context properly
            span = client.start_span(
                name=span_name,
                attributes=attributes,
                parent_span_id=parent_span_id,
                set_as_current=set_as_current,
            )

        # Track agent_state_changed spans for use as parent for metrics_collected
        if event_type == "agent_state_changed" and manager:
            manager._last_agent_state_changed_span_id = span.span_id

        # Set status for error events
        # Check event_type == "error" or hasattr(event_data, "error") to avoid
        # referencing ErrorEvent when LIVEKIT_AVAILABLE is False
        if event_type == "error" or (hasattr(event_data, "error") and event_data.error):
            span.set_status(
                SpanStatus.ERROR,
                (
                    str(event_data.error)
                    if hasattr(event_data, "error")
                    else "Error occurred"
                ),
            )

        # Finish span immediately (events are instantaneous)
        # Note: We don't need to restore context for metrics_collected since we never set it
        client.finish_span(span)

        # For speech_created events, start background task to update span with system prompt
        # (waiting for agent_activity to become available)
        if manager and event_type == "speech_created":
            # Check if we already have system prompt in attributes
            if "llm.system_prompt" not in attributes:
                # Start background task to wait for agent_activity and update span
                asyncio.create_task(_update_span_with_system_prompt(span, manager))

        return span

    except Exception as e:
        logger.warning(
            f"Failed to create span for event {event_type}: {e}", exc_info=True
        )
        return None


# =============================================================================
# Tool and Message Serialization Utilities
# (Moved from livekit_llm.py for cleaner organization)
# =============================================================================


def extract_available_tools(agent: Any) -> list[dict[str, Any]]:
    """
    Extract available tools from a LiveKit Agent.

    Args:
        agent: LiveKit Agent instance

    Returns:
        List of tool dictionaries with name, description, and args_schema
    """
    tools: list[dict[str, Any]] = []

    if not agent:
        return tools

    # Try to get tools from agent
    agent_tools = None
    if hasattr(agent, "tools"):
        agent_tools = agent.tools
    elif hasattr(agent, "_tools"):
        agent_tools = agent._tools

    if not agent_tools:
        return tools

    for tool in agent_tools:
        try:
            tool_info: dict[str, Any] = {}

            # Get tool name
            if hasattr(tool, "name"):
                tool_info["name"] = str(tool.name)
            elif hasattr(tool, "__name__"):
                tool_info["name"] = str(tool.__name__)
            elif hasattr(tool, "func") and hasattr(tool.func, "__name__"):
                tool_info["name"] = str(tool.func.__name__)
            else:
                tool_info["name"] = "unknown_tool"

            # Get tool description
            if hasattr(tool, "description"):
                tool_info["description"] = str(tool.description)
            elif hasattr(tool, "__doc__") and tool.__doc__:
                tool_info["description"] = str(tool.__doc__).strip()
            else:
                tool_info["description"] = ""

            # Get args schema if available
            if hasattr(tool, "args_schema"):
                args_schema = tool.args_schema
                if hasattr(args_schema, "model_json_schema"):
                    tool_info["args_schema"] = args_schema.model_json_schema()
                elif hasattr(args_schema, "schema"):
                    tool_info["args_schema"] = args_schema.schema()
                elif isinstance(args_schema, dict):
                    tool_info["args_schema"] = args_schema
            elif hasattr(tool, "parameters"):
                tool_info["args_schema"] = tool.parameters

            tools.append(tool_info)

        except Exception as e:
            logger.debug(f"Failed to extract tool info: {e}")
            continue

    return tools


def serialize_tools_for_attributes(tools: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Serialize tools list into span attributes format.

    Args:
        tools: List of tool dictionaries

    Returns:
        Dictionary of span attributes for tools
    """
    import json

    if not tools:
        return {}

    attributes: dict[str, Any] = {
        "llm.available_tools.count": len(tools),
        "llm.available_tools.names": [t.get("name", "unknown") for t in tools],
        "llm.available_tools.descriptions": [t.get("description", "") for t in tools],
    }

    # Add full schemas as JSON
    try:
        attributes["llm.available_tools.schemas"] = json.dumps(tools, default=str)
    except Exception as e:
        logger.debug(f"Failed to serialize tools schemas: {e}")

    return attributes


def serialize_chat_history(messages: list[Any]) -> list[dict[str, Any]]:
    """
    Serialize chat messages into a list of dictionaries.

    Args:
        messages: List of chat messages (ChatMessage, dict, or similar)

    Returns:
        List of serialized message dictionaries
    """
    serialized: list[dict[str, Any]] = []

    for msg in messages:
        try:
            msg_dict: dict[str, Any] = {}

            # Handle dict messages
            if isinstance(msg, dict):
                msg_dict = {
                    "role": msg.get("role", "unknown"),
                }

                # Extract content - handle both str and list with dict parts
                # Mirroring behavior in _serialize_chat_items to handle dict parts correctly
                content = msg.get("content", "")
                if isinstance(content, str):
                    msg_dict["content"] = content
                elif isinstance(content, list):
                    # Handle list of content parts (same logic as _serialize_chat_items)
                    text_parts = []
                    for part in content:
                        if isinstance(part, str):
                            text_parts.append(part)
                        elif hasattr(part, "text"):
                            text_parts.append(str(part.text))
                        elif isinstance(part, dict) and "text" in part:
                            text_parts.append(str(part["text"]))
                    msg_dict["content"] = "\n".join(text_parts) if text_parts else ""
                else:
                    msg_dict["content"] = str(content) if content else ""

                if msg.get("name"):
                    msg_dict["name"] = msg["name"]
                serialized.append(msg_dict)
                continue

            # Handle ChatMessage or similar objects
            if hasattr(msg, "role"):
                role = msg.role
                # Handle enum roles
                if hasattr(role, "value"):
                    msg_dict["role"] = str(role.value)
                else:
                    msg_dict["role"] = str(role)

            # Extract content
            if hasattr(msg, "text_content"):
                msg_dict["content"] = str(msg.text_content)
            elif hasattr(msg, "content"):
                content = msg.content
                if isinstance(content, str):
                    msg_dict["content"] = content
                elif isinstance(content, list):
                    # Handle list of content parts
                    text_parts = []
                    for part in content:
                        if isinstance(part, str):
                            text_parts.append(part)
                        elif hasattr(part, "text"):
                            text_parts.append(str(part.text))
                        elif isinstance(part, dict) and "text" in part:
                            text_parts.append(str(part["text"]))
                    msg_dict["content"] = "\n".join(text_parts)
                else:
                    msg_dict["content"] = str(content)

            # Extract name if present
            if hasattr(msg, "name") and msg.name:
                msg_dict["name"] = str(msg.name)

            if msg_dict:
                serialized.append(msg_dict)

        except Exception as e:
            logger.debug(f"Failed to serialize message: {e}")
            continue

    return serialized


def serialize_function_calls(function_calls: list[Any]) -> list[dict[str, Any]]:
    """
    Serialize function calls into a list of dictionaries.

    Args:
        function_calls: List of function call objects

    Returns:
        List of serialized function call dictionaries
    """
    import json

    serialized: list[dict[str, Any]] = []

    for call in function_calls:
        try:
            call_dict: dict[str, Any] = {}

            if isinstance(call, dict):
                call_dict = {
                    "name": call.get("name", "unknown"),
                    "arguments": call.get("arguments", ""),
                }
                if call.get("call_id"):
                    call_dict["call_id"] = call["call_id"]
                serialized.append(call_dict)
                continue

            # Handle FunctionCall objects
            if hasattr(call, "name"):
                call_dict["name"] = str(call.name)
            if hasattr(call, "arguments"):
                args = call.arguments
                if isinstance(args, str):
                    call_dict["arguments"] = args
                else:
                    call_dict["arguments"] = json.dumps(args, default=str)
            if hasattr(call, "call_id"):
                call_dict["call_id"] = str(call.call_id)

            if call_dict:
                serialized.append(call_dict)

        except Exception as e:
            logger.debug(f"Failed to serialize function call: {e}")
            continue

    return serialized


def _token_count(value: Any) -> Optional[int]:
    """A token count as an int, or None when it is absent or not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value != value or value in (float("inf"), float("-inf")) or value < 0:
        return None
    return int(value)


def llm_reasoning_tokens(
    *,
    prompt_tokens: Any,
    completion_tokens: Any,
    total_tokens: Any,
    native_reasoning: Any,
    provider: Any = "",
    model: Any = "",
    provider_tools: bool = False,
) -> tuple[Optional[int], int]:
    """
    Reasoning tokens for one LLM request, and its billable output tokens:
    ``completion_tokens`` plus any reasoning the provider left out of it.

    - A native ``reasoning_tokens`` count is used as is. It is inside
      completion, unless ``total == prompt + completion + reasoning`` shows the
      provider reports it separately.
    - Without one, reasoning is derived as ``total - prompt - completion``, but
      only for Gemini, whose older plugins report thoughts in the total alone,
      and only when all three counts are present and the total is non-zero
      (the Gemini plugin reports a missing total as 0). Other providers'
      totals can hold cache or tool tokens, so no reasoning is reported for
      them.
    - Nothing is derived when the request carried ``provider_tools``, Gemini's
      built-in search, URL context and similar (see
      ``gemini_builtin_tools_sent``): Gemini counts their results in the total
      too, and the usage cannot tell them apart from thoughts.

    Reasoning is ``None`` when there is nothing to report. A missing or
    malformed completion count bills as 0. Never raises on malformed counts.
    """
    prompt = _token_count(prompt_tokens)
    completion = _token_count(completion_tokens)
    total = _token_count(total_tokens)
    native = _token_count(native_reasoning)

    billable = completion or 0

    if native is not None and native > 0:
        disjoint = (
            prompt is not None
            and completion is not None
            and total is not None
            and total == prompt + completion + native
        )
        return native, billable + native if disjoint else billable

    hint = f"{provider or ''} {model or ''}".lower()
    if not any(name in hint for name in REASONING_IN_TOTAL_PROVIDERS):
        return None, billable
    if provider_tools or prompt is None or completion is None or not total:
        return None, billable
    derived = max(0, total - prompt - completion)
    return derived, billable + derived


def _flatten_tools(tools: Any) -> Iterator[Any]:
    if not isinstance(tools, (list, tuple)):
        return
    for tool in tools:
        nested = getattr(tool, "tools", None)
        if isinstance(nested, (list, tuple)):
            yield from _flatten_tools(nested)
        else:
            yield tool


@functools.lru_cache(maxsize=4)
def _accepts_mixed_tools(create_tools_config: Any) -> bool:
    try:
        parameters = inspect.signature(create_tools_config).parameters
    except (TypeError, ValueError):
        return False
    return "allow_mixed_tools" in parameters


def _gemini_plugin_mixes_tools(model: Any) -> bool:
    """Whether the loaded Gemini plugin sends built-in and function tools together to this model."""
    plugin_utils = sys.modules.get("livekit.plugins.google.utils")
    plugin_llm = sys.modules.get("livekit.plugins.google.llm")
    create_tools_config = getattr(plugin_utils, "create_tools_config", None)
    is_mixing_model = getattr(plugin_llm, "_is_gemini_3_or_newer", None) or getattr(
        plugin_llm, "_is_gemini_3_model", None
    )
    if not callable(create_tools_config) or not callable(is_mixing_model):
        return False
    if not _accepts_mixed_tools(create_tools_config):
        return False
    try:
        return bool(is_mixing_model(str(model)))
    except Exception:
        return False


def gemini_builtin_tools_sent(
    tools: Any, *, model: Any = "", provider: Any = ""
) -> bool:
    """
    Whether a Gemini request with these tools carries a built-in tool.

    livekit-plugins-google sends its built-in tools (``GoogleSearch``,
    ``URLContext`` and similar) and ignores other providers' tools. Next to a
    function tool it drops them, except from 1.6.6 on for Gemini 3 (and, in
    some versions, newer) models on the Gemini API, not Vertex AI. Only
    reads a plugin the app has already imported: importing it registers a
    LiveKit plugin, which raises off the main thread.
    """
    gemini_tool = getattr(
        sys.modules.get("livekit.plugins.google.tools"), "GeminiTool", None
    )
    if not isinstance(gemini_tool, type):
        return False
    try:
        from livekit.agents.llm import ProviderTool
    except ImportError:
        return False
    builtin = function = False
    for tool in _flatten_tools(tools):
        if isinstance(tool, gemini_tool):
            builtin = True
        elif not isinstance(tool, ProviderTool):
            function = True
    if not builtin or not function:
        return builtin
    return str(provider) != "Vertex AI" and _gemini_plugin_mixes_tools(model)
