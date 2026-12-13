"""The audio upload names and types the file from the metadata it is given."""

from unittest.mock import Mock, patch

import pytest

from noveum_trace.core.config import Config
from noveum_trace.transport.http_transport import HttpTransport, audio_file_type


@pytest.mark.parametrize(
    ("metadata", "expected"),
    [
        ({"format": "ogg", "content_type": "audio/ogg"}, ("ogg", "audio/ogg")),
        ({"format": "ogg"}, ("ogg", "audio/ogg")),
        ({"format": "OPUS"}, ("ogg", "audio/ogg")),
        ({"content_type": "audio/mpeg"}, ("mp3", "audio/mpeg")),
        ({"format": "wav"}, ("wav", "audio/wav")),
        ({"format": "flac"}, ("flac", "audio/flac")),
        ({}, ("wav", "audio/wav")),
        (None, ("wav", "audio/wav")),
        ({"format": "tar", "content_type": "application/x-tar"}, ("wav", "audio/wav")),
    ],
)
def test_audio_file_type(metadata, expected):
    assert audio_file_type(metadata) == expected


def _upload(metadata):
    config = Config.create(api_key="test-key")
    with patch("noveum_trace.transport.http_transport.BatchProcessor"):
        transport = HttpTransport(config)
        transport.session = Mock()
        transport.session.headers = {"Authorization": "Bearer test-key"}
        response = Mock()
        response.status_code = 201
        response.json.return_value = {"success": True}
        transport.session.post = Mock(return_value=response)
        transport._send_single_audio(
            {
                "audio_uuid": "au-1",
                "trace_id": "trace-1",
                "span_id": "span-1",
                "audio_data": b"OggS",
                "timestamp": "2026-12-13T00:00:00Z",
                "metadata": metadata,
            }
        )
        return transport.session.post.call_args.kwargs["files"]["file"]


def test_ogg_recording_is_uploaded_as_ogg():
    name, data, content_type = _upload(
        {"format": "ogg", "type": "stt", "content_type": "audio/ogg"}
    )
    assert (name, data, content_type) == ("au-1.ogg", b"OggS", "audio/ogg")


def test_audio_without_a_format_is_still_uploaded_as_wav():
    name, _data, content_type = _upload({})
    assert (name, content_type) == ("au-1.wav", "audio/wav")
