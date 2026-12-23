"""trace_context(user_id=..., session_id=..., request_id=...) reaches the trace."""

import noveum_trace


def exported_metadata(client):
    return [
        call.args[0].to_dict()["metadata"]
        for call in client.transport.export_trace.call_args_list
    ]


def test_traces_started_in_the_block_get_the_ids(client_with_mocked_transport):
    with noveum_trace.trace_context(user_id="u-1", session_id="s-1", request_id=7):
        with noveum_trace.trace_operation("inside"):
            pass
    with noveum_trace.trace_operation("outside"):
        pass
    inside, outside = exported_metadata(client_with_mocked_transport)
    assert (inside["user_id"], inside["session_id"], inside["request_id"]) == (
        "u-1",
        "s-1",
        "7",
    )
    assert outside["session_id"] is None


def test_active_trace_gets_the_session_id(client_with_mocked_transport):
    client = client_with_mocked_transport
    trace = client.start_trace("request")
    with noveum_trace.trace_context(session_id="s-1"):
        pass
    client.finish_trace(trace)
    assert exported_metadata(client)[0]["session_id"] == "s-1"


def test_ids_already_on_the_trace_are_kept(client_with_mocked_transport):
    client = client_with_mocked_transport
    trace = client.start_trace("request")
    trace.set_metadata(session_id="mine")
    with noveum_trace.trace_context(session_id="other", user_id="u-1"):
        pass
    client.finish_trace(trace)
    metadata = exported_metadata(client)[0]
    assert (metadata["session_id"], metadata["user_id"]) == ("mine", "u-1")
