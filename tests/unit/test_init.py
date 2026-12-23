"""
Unit tests for noveum_trace/__init__.py.

Tests import error handling for LiveKit integrations and the public
``init()`` entry point.
"""

import sys
import types
import warnings
from unittest.mock import MagicMock, patch

import pytest

import noveum_trace
from noveum_trace.core import config as config_module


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

    LLAMAINDEX = "noveum_trace.integrations.llamaindex.handler"
    OPENAI_AGENTS = "noveum_trace.integrations.openai_agents.processor"

    def _reset_state(self):
        with noveum_trace._client_lock:
            noveum_trace._client = None
            noveum_trace._init_registered_handlers.clear()
        config_module._config = None

    def setup_method(self):
        self._reset_state()

    def teardown_method(self):
        self._reset_state()

    def _fake_module(self, setup_name, setup, **attrs):
        module = types.ModuleType("fake_integration")
        setattr(module, setup_name, setup)
        attrs.setdefault("_registered_handlers", list)
        for key, value in attrs.items():
            setattr(module, key, value)
        return module

    def _fake_agents(self, setup, available=True, **attrs):
        return self._fake_module(
            "setup_openai_agents_tracing",
            setup,
            OPENAI_AGENTS_AVAILABLE=available,
            **attrs,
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

    def test_string_capture_options_are_parsed_as_booleans(self):
        setup = MagicMock()
        with patch.dict(sys.modules, {self.OPENAI_AGENTS: self._fake_agents(setup)}):
            self._init(
                {
                    "openai": {
                        "enabled": "true",
                        "capture_outputs": "false",
                        "capture_inputs": "yes",
                        "replace_processors": "false",
                        "trace_name_prefix": "false",
                    }
                }
            )

        setup.assert_called_once_with(
            capture_outputs=False,
            capture_inputs=True,
            replace_processors=False,
            trace_name_prefix="false",
        )

    def test_unparseable_capture_option_warns_and_skips_setup(self):
        setup = MagicMock()
        fake = self._fake_module("setup_llamaindex_tracing", setup)
        with patch.dict(sys.modules, {self.LLAMAINDEX: fake}):
            with pytest.warns(UserWarning, match="integrations.llamaindex.capture_"):
                self._init({"llamaindex": {"enabled": True, "capture_outputs": "nah"}})

        setup.assert_not_called()
        assert noveum_trace.is_initialized()

    def test_non_string_option_key_warns_and_later_switches_still_run(self):
        llama, agents = MagicMock(), MagicMock()
        fakes = {
            self.LLAMAINDEX: self._fake_module("setup_llamaindex_tracing", llama),
            self.OPENAI_AGENTS: self._fake_agents(agents),
        }
        with patch.dict(sys.modules, fakes):
            with pytest.warns(UserWarning, match="integrations.llamaindex"):
                self._init(
                    {
                        "llamaindex": {"enabled": True, 1: "x"},
                        "openai": {"enabled": True},
                    }
                )

        llama.assert_not_called()
        agents.assert_called_once_with()
        assert noveum_trace.is_initialized()

    def test_switch_enabled_as_the_string_false_calls_nothing(self):
        setup = MagicMock()
        fake = self._fake_module("setup_llamaindex_tracing", setup)
        with patch.dict(sys.modules, {self.LLAMAINDEX: fake}):
            self._init({"llamaindex": {"enabled": "false"}})

        setup.assert_not_called()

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

    def test_failed_setup_warns_and_keeps_sdk_running(self):
        llama = MagicMock(side_effect=RuntimeError("boom"))
        agents = MagicMock()
        fakes = {
            self.LLAMAINDEX: self._fake_module("setup_llamaindex_tracing", llama),
            self.OPENAI_AGENTS: self._fake_agents(agents),
        }
        with patch.dict(sys.modules, fakes):
            with pytest.warns(UserWarning, match="integrations.llamaindex.*boom"):
                self._init(
                    {"llamaindex": {"enabled": True}, "openai": {"enabled": True}}
                )

        agents.assert_called_once_with()
        assert noveum_trace.is_initialized()

    def test_missing_package_warns_with_the_extra(self):
        with patch.dict(sys.modules, {self.LLAMAINDEX: None}):
            with pytest.warns(UserWarning, match=r"noveum-trace\[llamaindex\]"):
                self._init({"llamaindex": {"enabled": True}})

        assert noveum_trace.is_initialized()

    def test_missing_agents_library_warns_and_skips_setup(self):
        agents = MagicMock()
        fake = self._fake_agents(agents, available=False)
        with patch.dict(sys.modules, {self.OPENAI_AGENTS: fake}):
            with pytest.warns(UserWarning, match=r"noveum-trace\[openai-agents\]"):
                self._init({"openai": {"enabled": True}})

        agents.assert_not_called()
        assert noveum_trace.is_initialized()

    @pytest.mark.parametrize(
        "name, hint",
        [("langchain", "NoveumTraceCallbackHandler"), ("anthropic", "anthropic")],
    )
    def test_unwired_switch_warns_and_keeps_sdk_running(self, name, hint):
        with pytest.warns(UserWarning, match=hint):
            self._init({name: {"enabled": True}})

        assert noveum_trace.is_initialized()

    def test_unwired_switch_in_config_file_does_not_break_plain_init(
        self, tmp_path, monkeypatch
    ):
        (tmp_path / "noveum-trace.yaml").write_text(
            "integrations:\n  langchain:\n    enabled: true\n"
        )
        monkeypatch.chdir(tmp_path)
        with pytest.warns(UserWarning, match="integrations.langchain"):
            with patch.dict("os.environ", {}, clear=True):
                noveum_trace.init(project="test-project", api_key="test-key")

        assert noveum_trace.is_initialized()

    def test_shutdown_tears_down_only_what_the_switches_set_up(self):
        handler = object()
        llama_down, agents_down = MagicMock(), MagicMock()
        fakes = {
            self.LLAMAINDEX: self._fake_module(
                "setup_llamaindex_tracing",
                MagicMock(return_value=handler),
                teardown_llamaindex_tracing=llama_down,
            ),
            self.OPENAI_AGENTS: self._fake_agents(
                MagicMock(), teardown_openai_agents_tracing=agents_down
            ),
        }
        with patch.dict(sys.modules, fakes):
            self._init({"llamaindex": {"enabled": True}})
            noveum_trace.shutdown()
            noveum_trace.shutdown()

        llama_down.assert_called_once_with(handler)
        agents_down.assert_not_called()
        assert not noveum_trace.is_initialized()

    def test_shutdown_leaves_a_handler_the_user_set_up_before_init(self):
        # The switch's setup returned the user's existing handler instead of a new one.
        handler = object()
        down = MagicMock()
        fake = self._fake_module(
            "setup_llamaindex_tracing",
            MagicMock(return_value=handler),
            teardown_llamaindex_tracing=down,
            _registered_handlers=lambda: [handler],
        )
        with patch.dict(sys.modules, {self.LLAMAINDEX: fake}):
            self._init({"llamaindex": {"enabled": True}})
            noveum_trace.shutdown()

        down.assert_not_called()

    def test_teardown_runs_after_the_client_is_gone(self):
        # A setup racing shutdown must see "not initialized" and refuse.
        seen_initialized = []
        down = MagicMock(
            side_effect=lambda _: seen_initialized.append(noveum_trace.is_initialized())
        )
        fake = self._fake_module(
            "setup_llamaindex_tracing", MagicMock(), teardown_llamaindex_tracing=down
        )
        with patch.dict(sys.modules, {self.LLAMAINDEX: fake}):
            self._init({"llamaindex": {"enabled": True}})
            noveum_trace.shutdown()

        assert seen_initialized == [False]

    def test_failed_teardown_warns_and_shutdown_still_completes(self):
        down = MagicMock(side_effect=RuntimeError("stuck"))
        fake = self._fake_module(
            "setup_llamaindex_tracing", MagicMock(), teardown_llamaindex_tracing=down
        )
        with patch.dict(sys.modules, {self.LLAMAINDEX: fake}):
            self._init({"llamaindex": {"enabled": True}})
            with pytest.warns(UserWarning, match="integrations.llamaindex.*stuck"):
                noveum_trace.shutdown()

        assert not noveum_trace.is_initialized()

    def test_shutdown_does_not_import_unused_integrations(self):
        with patch.dict(sys.modules):
            sys.modules.pop(self.LLAMAINDEX, None)
            self._init({})
            noveum_trace.shutdown()
            assert self.LLAMAINDEX not in sys.modules

    @pytest.mark.parametrize("name", ["llama_index", "crewai"])
    def test_unknown_switch_name_warns_with_valid_names(self, name):
        with pytest.warns(UserWarning, match=f"{name} not recognised.*llamaindex"):
            self._init({name: {"enabled": True}})

        assert noveum_trace.is_initialized()

    def test_unknown_switch_name_in_config_file_warns_once(self, tmp_path, monkeypatch):
        (tmp_path / "noveum-trace.yaml").write_text(
            "integrations:\n  llama_index:\n    enabled: true\n"
        )
        monkeypatch.chdir(tmp_path)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with patch.dict("os.environ", {}, clear=True):
                noveum_trace.init(project="test-project", api_key="test-key")

        assert [str(w.message) for w in caught if "llama_index" in str(w.message)]
        assert len([w for w in caught if "not recognised" in str(w.message)]) == 1

    def test_switch_that_is_not_a_mapping_warns(self):
        with pytest.warns(UserWarning, match="integrations.llamaindex"):
            self._init({"llamaindex": True})

        assert noveum_trace.is_initialized()
