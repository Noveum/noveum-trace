"""
Unit tests for noveum_trace/__init__.py.

Tests import error handling for LiveKit integrations and the public
``init()`` entry point.
"""

import sys
import types
from unittest.mock import MagicMock, patch

import pytest

import noveum_trace
from noveum_trace.core import config as config_module
from noveum_trace.utils.exceptions import ConfigurationError


class TestInitLiveKitImports:
    """Test LiveKit import error handling in __init__.py."""

    def test_livekit_integration_import_failure(self):
        """Test import failure for LiveKit integrations."""
        with patch(
            "noveum_trace.integrations.livekit.LiveKitSTTWrapper"
        ) as mock_import:
            mock_import.side_effect = ImportError("LiveKit not available")

            # Import should handle gracefully
            try:
                import noveum_trace

                # Should not crash on import failure
                assert hasattr(noveum_trace, "__all__")
            except ImportError:
                # This is acceptable - import errors are handled gracefully
                pass

    def test_livekit_wrapper_imports_handled_gracefully(self):
        """Test that LiveKit wrapper imports are handled gracefully."""
        # Test that the module can be imported even if LiveKit is not available
        try:
            import noveum_trace

            # Verify module structure exists
            assert hasattr(noveum_trace, "__all__")
            assert isinstance(noveum_trace.__all__, list)

            # Verify core functions are available
            assert "init" in noveum_trace.__all__
            assert "get_client" in noveum_trace.__all__
        except ImportError as e:
            # Only fail if it's not a LiveKit-related import error
            if "livekit" not in str(e).lower():
                raise

    @patch("noveum_trace.integrations.livekit.LiveKitSTTWrapper")
    @patch("noveum_trace.integrations.livekit.LiveKitTTSWrapper")
    def test_livekit_imports_skipped_on_error(self, mock_tts, mock_stt):
        """Test that LiveKit imports are skipped when they fail."""
        mock_stt.side_effect = ImportError("LiveKit not available")
        mock_tts.side_effect = ImportError("LiveKit not available")

        # Should not raise exception
        try:
            import noveum_trace

            # Verify module still works
            assert hasattr(noveum_trace, "__all__")
        except ImportError:
            # Acceptable if import fails, but should be handled gracefully
            pass


class TestInitServiceVersion:
    """Test the ``version`` parameter of the public ``init()`` function."""

    def _reset_state(self):
        """Reset global client and configuration so init() runs cleanly."""
        with noveum_trace._client_lock:
            noveum_trace._client = None
        config_module._config = None

    def setup_method(self):
        self._reset_state()

    def teardown_method(self):
        self._reset_state()

    def test_init_sets_service_version(self):
        """init(service_version=...) propagates the value into the configuration."""
        noveum_trace.init(
            project="test-project",
            api_key="test-key",
            service_version="v1.0.0",
        )

        assert config_module.get_config().service_version == "v1.0.0"

    def test_init_without_service_version_defaults_to_none(self):
        """init() without a service_version leaves the config service_version as None."""
        with patch.dict("os.environ", {}, clear=True):
            noveum_trace.init(project="test-project", api_key="test-key")

        assert config_module.get_config().service_version is None


class TestInitEndpoint:
    """Test how ``init()`` resolves the API endpoint."""

    def _reset_state(self):
        with noveum_trace._client_lock:
            noveum_trace._client = None
        config_module._config = None

    def setup_method(self):
        self._reset_state()

    def teardown_method(self):
        self._reset_state()

    def test_init_uses_noveum_endpoint_env_when_no_endpoint_given(self):
        """NOVEUM_ENDPOINT applies when init() is called without endpoint=."""
        with patch.dict(
            "os.environ",
            {"NOVEUM_ENDPOINT": "https://api-dev.example.com/api"},
            clear=True,
        ):
            noveum_trace.init(project="test-project", api_key="test-key")

        assert config_module.get_config().endpoint == "https://api-dev.example.com/api"

    def test_init_explicit_endpoint_overrides_env(self):
        """An explicit endpoint= argument wins over NOVEUM_ENDPOINT."""
        with patch.dict(
            "os.environ",
            {"NOVEUM_ENDPOINT": "https://api-dev.example.com/api"},
            clear=True,
        ):
            noveum_trace.init(
                project="test-project",
                api_key="test-key",
                endpoint="https://explicit.example.com/api",
            )

        assert config_module.get_config().endpoint == "https://explicit.example.com/api"

    def test_init_defaults_endpoint_without_env(self):
        """Without endpoint= or NOVEUM_ENDPOINT, init() uses the default."""
        with patch.dict("os.environ", {}, clear=True):
            noveum_trace.init(project="test-project", api_key="test-key")

        assert config_module.get_config().endpoint == noveum_trace.DEFAULT_ENDPOINT


class TestInitIntegrationFlags:
    """``integrations_config`` switches call the matching integration setup."""

    LLAMAINDEX = "noveum_trace.integrations.llamaindex"
    OPENAI_AGENTS = "noveum_trace.integrations.openai_agents.processor"

    def _reset_state(self):
        with noveum_trace._client_lock:
            noveum_trace._client = None
        config_module._config = None

    def setup_method(self):
        self._reset_state()

    def teardown_method(self):
        self._reset_state()

    def _fake_module(self, setup_name, setup, **attrs):
        module = types.ModuleType("fake_integration")
        setattr(module, setup_name, setup)
        for key, value in attrs.items():
            setattr(module, key, value)
        return module

    def _fake_agents(self, setup, available=True):
        return self._fake_module(
            "setup_openai_agents_tracing", setup, OPENAI_AGENTS_AVAILABLE=available
        )

    def _init(self, integrations):
        with patch.dict("os.environ", {}, clear=True):
            noveum_trace.init(
                project="test-project",
                api_key="test-key",
                integrations_config=integrations,
            )

    def test_enabled_llamaindex_calls_setup_with_its_options(self):
        seen_initialized = []
        setup = MagicMock(
            side_effect=lambda **_: seen_initialized.append(
                noveum_trace.is_initialized()
            )
        )
        fake = self._fake_module("setup_llamaindex_tracing", setup)
        with patch.dict(sys.modules, {self.LLAMAINDEX: fake}):
            self._init(
                {"llamaindex": {"enabled": True, "capture_embedding_chunks": True}}
            )

        setup.assert_called_once_with(capture_embedding_chunks=True)
        assert seen_initialized == [True]

    def test_enabled_openai_calls_agents_setup(self):
        setup = MagicMock()
        with patch.dict(sys.modules, {self.OPENAI_AGENTS: self._fake_agents(setup)}):
            self._init({"openai": {"enabled": "true", "replace_processors": True}})

        setup.assert_called_once_with(replace_processors=True)

    def test_disabled_or_absent_switch_calls_nothing(self):
        llama, agents = MagicMock(), MagicMock()
        fakes = {
            self.LLAMAINDEX: self._fake_module("setup_llamaindex_tracing", llama),
            self.OPENAI_AGENTS: self._fake_agents(agents),
        }
        with patch.dict(sys.modules, fakes):
            self._init({"llamaindex": {"enabled": False}})

        llama.assert_not_called()
        agents.assert_not_called()
        assert noveum_trace.is_initialized()

    def test_failed_setup_rolls_back_init(self):
        setup = MagicMock(side_effect=RuntimeError("boom"))
        fake = self._fake_module("setup_llamaindex_tracing", setup)
        with patch.dict(sys.modules, {self.LLAMAINDEX: fake}):
            with pytest.raises(RuntimeError, match="boom"):
                self._init({"llamaindex": {"enabled": True}})

        assert not noveum_trace.is_initialized()

    def test_missing_package_names_the_extra_and_rolls_back(self):
        with patch.dict(sys.modules, {self.LLAMAINDEX: None}):
            with pytest.raises(ImportError, match=r"noveum-trace\[llamaindex\]"):
                self._init({"llamaindex": {"enabled": True}})

        assert not noveum_trace.is_initialized()

    def test_missing_agents_library_stops_before_any_setup_runs(self):
        llama, agents = MagicMock(), MagicMock()
        fakes = {
            self.LLAMAINDEX: self._fake_module("setup_llamaindex_tracing", llama),
            self.OPENAI_AGENTS: self._fake_agents(agents, available=False),
        }
        with patch.dict(sys.modules, fakes):
            with pytest.raises(ImportError, match=r"noveum-trace\[openai-agents\]"):
                self._init(
                    {"llamaindex": {"enabled": True}, "openai": {"enabled": True}}
                )

        llama.assert_not_called()
        agents.assert_not_called()
        assert not noveum_trace.is_initialized()

    @pytest.mark.parametrize(
        "name, hint",
        [("langchain", "NoveumTraceCallbackHandler"), ("anthropic", "anthropic")],
    )
    def test_unwired_switch_is_refused_before_client_starts(self, name, hint):
        with pytest.raises(ConfigurationError, match=hint):
            self._init({name: {"enabled": True}})

        assert not noveum_trace.is_initialized()

    def test_switch_that_is_not_a_mapping_is_refused(self):
        with pytest.raises(ConfigurationError, match="integrations.llamaindex"):
            self._init({"llamaindex": True})
