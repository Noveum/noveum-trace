"""Shadow and Off policies must never stop a call.

Policies come from backend-shaped rows through the real HTTP client mapping and
the poller, because the original bug was the mode being lost on that path.
"""

import logging
import uuid

import httpx
import pytest

from noveum_trace.guard.api_client import GuardAPIClient
from noveum_trace.guard.api_client_http import _normalize_policy
from noveum_trace.guard.decision import PolicyDecision
from noveum_trace.guard.engine import PolicyEngine
from noveum_trace.guard.policies.base import AbstractPolicy
from noveum_trace.guard.policies.cost_cap import CostCapPolicy
from noveum_trace.guard.poller import PolicyPoller
from noveum_trace.guard.transport.sync_transport import NoveumTransport
from noveum_trace.guard.types import (
    ParsedRequest,
    ParsedResponse,
    Phase,
    PolicyContext,
    PolicyMode,
)

ENGINE_LOGGER = logging.getLogger("noveum_trace.guard.engine")


@pytest.fixture
def engine_log(caplog):
    """caplog attached to the engine logger itself.

    setup_sdk_logging() stops noveum_trace loggers from propagating to root, so
    plain caplog sees nothing once another test has initialised the SDK.
    """
    ENGINE_LOGGER.addHandler(caplog.handler)
    propagate, ENGINE_LOGGER.propagate = ENGINE_LOGGER.propagate, False
    with caplog.at_level(logging.DEBUG, logger=ENGINE_LOGGER.name):
        yield caplog
    ENGINE_LOGGER.propagate = propagate
    ENGINE_LOGGER.removeHandler(caplog.handler)


def _ctx() -> PolicyContext:
    return PolicyContext(
        project_id="proj",
        organization_id=None,
        environment="test",
        trace_id=None,
        span_id=None,
        call_id=str(uuid.uuid4()),
    )


def _req() -> ParsedRequest:
    return ParsedRequest(
        provider="openai",
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hello"}],
        stream=False,
        max_tokens=100,
        estimated_input_tokens=50,
        raw_body=b"{}",
    )


def _resp() -> ParsedResponse:
    return ParsedResponse(
        model="gpt-4o-mini", text="hi", input_tokens=5, output_tokens=5, cost_usd=0.01
    )


def _cost_row(mode, max_usd=1.0):
    return {
        "type": "COST_CAP",
        "name": "cap",
        "enabled": True,
        "failClosed": True,
        "mode": mode,
        "config": {"window": "30d_rolling", "maxUsd": max_usd},
    }


def _rate_row(mode):
    return {
        "type": "RATE_LIMIT",
        "name": "limit",
        "enabled": True,
        "failClosed": True,
        "mode": mode,
        "config": {"windows": [{"period": "1m", "maxRequests": 5}]},
    }


class _Backend(GuardAPIClient):
    """Backend double: serves rows as the HTTP client maps them, over the limit."""

    supports_reservation = False

    def __init__(self, *rows) -> None:
        super().__init__()
        self.rows = list(rows)

    def fetch_remote_policies(self, project_id):
        return [p for r in self.rows if (p := _normalize_policy(r)) is not None]

    def get_state(self, project_id, window=None):
        return {"spend": 50.0, "rate": {"requests_1m": 99}}


def _guard(*rows):
    api = _Backend(*rows)
    engine = PolicyEngine(api_client=api)
    poller = PolicyPoller(engine, project_id="proj", context=_ctx())
    poller.force_refresh()
    return api, engine, poller


@pytest.mark.parametrize("row", [_cost_row, _rate_row])
class TestBackendModes:
    @pytest.mark.parametrize("mode", ["SHADOW", "OFF"])
    def test_call_reaches_provider_and_is_metered(self, row, mode):
        api, engine, _ = _guard(row(mode))
        sent = []

        def provider(request):
            sent.append(request)
            return httpx.Response(
                200,
                json={
                    "model": "gpt-4o-mini",
                    "choices": [{"message": {"content": "hi"}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5},
                },
            )

        transport = NoveumTransport(engine, _ctx(), inner=httpx.MockTransport(provider))
        with httpx.Client(transport=transport) as client:
            response = client.post(
                "https://api.openai.com/v1/chat/completions",
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )

        assert response.status_code == 200
        assert len(sent) == 1
        assert api.current_rate("proj")["requests_1m"] == 1
        assert api.blocked_events("proj") == []

    @pytest.mark.parametrize("mode", ["ENFORCE", None, "SOMETHING_NEW"])
    def test_other_modes_still_block(self, row, mode):
        api, engine, _ = _guard(row(mode))
        block, _ran = engine.pre_call(_req(), _ctx())
        assert block is not None
        assert len(api.blocked_events("proj")) == 1

    def test_mode_change_reaches_a_running_policy(self, row):
        api, engine, poller = _guard(row("ENFORCE"))
        for mode, blocks in [
            ("SHADOW", False),
            ("ENFORCE", True),
            ("OFF", False),
            (None, True),
        ]:
            api.rows = [row(mode)]
            poller.force_refresh()
            block, _ran = engine.pre_call(_req(), _ctx())
            assert (block is not None) is blocks, mode


class TestShadow:
    def test_enforced_policy_still_blocks_beside_a_shadow_one(self):
        _, engine, _ = _guard(_cost_row("SHADOW"), _rate_row("ENFORCE"))
        block, _ran = engine.pre_call(_req(), _ctx())
        assert block is not None
        assert block.policy_name == "limit"

    def test_warns_once_until_back_under_the_limit(self, engine_log):
        api, engine, poller = _guard(_cost_row("SHADOW"))

        def warnings_after_calls(n):
            engine_log.clear()
            for _ in range(n):
                engine.pre_call(_req(), _ctx())
            return [r for r in engine_log.records if r.levelno == logging.WARNING]

        first = warnings_after_calls(3)
        assert len(first) == 1
        assert "'cap' is in Shadow mode" in first[0].getMessage()
        assert warnings_after_calls(2) == []

        api.rows = [_cost_row("SHADOW", max_usd=1000.0)]
        poller.force_refresh()
        assert warnings_after_calls(1) == []

        api.rows = [_cost_row("SHADOW")]
        poller.force_refresh()
        assert len(warnings_after_calls(2)) == 1

    def test_off_logs_nothing(self, engine_log):
        _, engine, _ = _guard(_cost_row("OFF"))
        engine.pre_call(_req(), _ctx())
        assert engine_log.records == []

    def test_policy_exception_does_not_block(self):
        class Broken(AbstractPolicy):
            name = "broken"
            policy_mode = PolicyMode.shadow

            def pre(self, parsed, ctx, deps):
                raise RuntimeError("boom")

        engine = PolicyEngine(api_client=GuardAPIClient())
        engine.attach(Broken())
        block, _ran = engine.pre_call(_req(), _ctx())
        assert block is None

    def test_post_block_is_not_applied_and_stream_is_not_buffered(self):
        class BlocksAfter(AbstractPolicy):
            name = "blocks_after"
            can_block_post = True

            def post(self, resp, ctx, decision, deps):
                return PolicyDecision.block(self.name, Phase.post, reason="no")

        policy = BlocksAfter()
        engine = PolicyEngine(api_client=GuardAPIClient())
        engine.attach(policy)

        def post_verdict():
            ctx = _ctx()
            _, ran = engine.pre_call(_req(), ctx)
            return engine.post_call(_resp(), ctx, ran)

        assert engine.has_post_blocking_policies()
        assert post_verdict() is not None
        policy.policy_mode = PolicyMode.shadow
        assert not engine.has_post_blocking_policies()
        assert post_verdict() is None

    def test_strict_reservation_cap_counts_spend_it_did_not_reserve(self):
        api = GuardAPIClient()
        cap = CostCapPolicy(max_usd=0.0, project_id="proj")
        cap.policy_mode = PolicyMode.shadow
        engine = PolicyEngine(api_client=api)
        engine.attach(cap)

        ctx = _ctx()
        block, ran = engine.pre_call(_req(), ctx)
        assert block is None
        engine.post_call(_resp(), ctx, ran)
        assert api.current_spend("proj") == pytest.approx(0.01)
        assert api.inflight_count() == 0
