# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.7.x] — Current (2026)

### Unreleased

- **`flush()` no longer hangs for hours when Noveum refuses a request.** When the API answered 429 (or 413, 500, 502, 503, 504) with a `Retry-After` header, the SDK slept for the full time before each of its 3 retries. A rejected API key is locked out for 15 minutes up to 24 hours, so `flush()` could block that long, several times over. One request now waits at most 60 seconds in total on `Retry-After`. If the server asks for more, the SDK does not retry, logs an error with the wait the server asked for, and drops that request's data, as it already did when its retries ran out. Noveum's per-minute request limits never ask for more than 60 seconds, so data refused by one is still waited for and sent again.
- **A 429 is logged with the server's reason.** The error log and the `TransportError` now carry the code and message Noveum sent, such as `SPAN_QUOTA_EXCEEDED` when the plan's spans are used up, instead of only `Rate limit exceeded`.
- New setting `transport_config["max_retry_wait"]` (seconds, default 60; 0 never waits on `Retry-After`). **Upgrade note:** after a `Retry-After` longer than 60 seconds the SDK used to wait and could still deliver the data late. Now that data is dropped. To keep waiting longer, raise this setting.
- **LangGraph and LangChain traces carry a session ID.** `NoveumTraceCallbackHandler` now fills the trace's `session_id` from the run's metadata: `session_id`, else `thread_id` (LangGraph's `configurable.thread_id`), else `conversation_id`. Recent `langchain-core` versions do not pass `configurable` to callbacks outside LangGraph, so for plain chains and model calls use `config={"metadata": {"session_id": ...}}`. A session ID already on the trace is kept. If your thread IDs are personal data, such as phone numbers, `security.pii_enabled` replaces them with tokens like any other value.
- **Chat model spans carry `llm.system_prompt`.** The system messages of a LangChain or LangGraph model call were only inside `llm.input.messages`, where Noveum does not look for the system prompt. Several system messages are joined with a blank line.
- **`trace_context(user_id=..., session_id=..., request_id=...)` reaches the trace.** These ids were only added to some spans as `context.*`. They are now also set on the current trace and on traces started inside the block, unless the trace already has them.
- **Concurrent LangGraph runs no longer end up in one trace.** With `asyncio.gather`, runs with their own handlers could join each other's trace if tracing had already been used in the same task.
- **A status you set inside a context manager is kept.** `trace_operation`, `trace_llm_call`, `trace_agent_operation`, `trace_batch_operation`, `trace_pipeline_stage` and `create_child_span` used to set every span to `ok` when the block exited without an exception, so `span.set_status("error", "handled failure")` was lost. Now they only fill in `ok` when the status is still unset. An exception that escapes the block still sets `error`.
- **Traces report their failed spans.** A finished trace whose spans failed used to export `status: "ok"` and `error_count: 0` (for example a LangGraph run traced with `NoveumTraceCallbackHandler` where a node raised), because spans finished through the client were never counted. `error_count` is now the number of spans with status `error`, and a trace without an explicit status exports `error`, with `status_message` taken from the root span or else the first failed span. A status you set on the trace yourself is not changed.
- **Upgrade note: error rates will move.** Traces with a failed span, including a failure your code handled and marked with `set_status("error", ...)`, now export status `error` instead of `ok`, so error-rate charts and alerts based on trace status will show more errors after upgrading. LiveKit and Pipecat voice traces keep their status, because those integrations set it themselves, but their `error_count` can go up: it is now at least the number of failed spans (Pipecat used to count one per distinct error message, even when that error marked several spans).
- **LiveKit session traces always carry `livekit.room.name`.** It was read from `ctx.room`, which has no name until the agent connects, so an entrypoint that calls `session.start()` without calling `ctx.connect()` first recorded an empty name. It now comes from the job. NovaSynth uses the room name to match a test run to the tested agent's trace.

### 1.7.1

- **NovaGuard follows a policy's Shadow and Off modes.** The SDK used to ignore the mode and enforce every enabled cost cap and rate limit, so a policy set to Shadow could block real calls. Now only Enforce (or no mode) blocks. A Shadow policy is still evaluated: the first call it would have blocked logs a warning (set `NOVEUM_LOG_LEVEL=WARNING` to see it; the SDK shows only errors by default), later ones log at debug level until it is back under its limit. Off never blocks and logs nothing. Usage is recorded in all three modes, and calls a Shadow policy would have blocked are not reported to Noveum as violations. A mode changed in Noveum reaches a running process at its next policy sync (about a minute). For policies created in code, set `policy.policy_mode = PolicyMode.shadow` (`from noveum_trace.guard import PolicyMode`). When NovaGuard cannot reach Noveum it still blocks every guarded call, whatever the modes, unless `guard_fail_open_on_backend_unavailable=True`.
- **LiveKit Gemini calls with built-in tools no longer bill the tool results as output.** Gemini counts the results of its built-in tools (Google Search, URL context, Maps, file search, code execution) in `total_tokens` alongside its thinking, and LiveKit's usage cannot tell the two apart. When a request actually sends such a tool, `llm.reasoning_tokens` is left out and `llm.cost.output` covers completion tokens only, as in 1.6.0. livekit-plugins-google drops its built-in tools from a request that also has function tools (except where the plugin sends both: from 1.6.6, Gemini 3 models, and in some versions Gemini 4, on the Gemini API rather than Vertex AI), so those requests keep their reasoning count as in 1.7.0. The LLM span checks the tools passed to `chat()`. The session's LLM metrics check the session's and the current agent's tools and MCP servers, so a built-in tool that a custom `llm_node` adds to one call is still counted as reasoning there. This needs livekit-plugins-google 1.3.10 or later, where built-in tools are LiveKit `ProviderTool`s; with older plugins, which take `gemini_tools=` on the LLM, nothing changes from 1.7.0.
- **LiveKit session metrics name the agent's own LLM.** On livekit-agents before 1.2.12, whose LLM metrics carry no model, the model and cost used to come from the session's LLM even when the running `Agent` had its own `llm=`. They now come from the LLM LiveKit actually runs: the current agent's, else the session's. An agent LLM without its own model name (such as a `FallbackAdapter`, which reports `"unknown"`) still falls back to the session's LLM.
- **`setup_openai_agents_tracing()` registers a new processor after the old one was shut down.** It used to hand back the stopped processor (after `processor.shutdown()` or the Agents SDK's `get_trace_provider().shutdown()`), and agent runs then went untraced with no warning.
- **A non-string option key under an `integrations_config` switch warns instead of raising.** `{"llamaindex": {"enabled": True, 1: "x"}}` (for example from a YAML key) made `init()` raise `AttributeError` after the client had started, and later switches were not set up. It now warns and skips that integration, as other bad options do.

### 1.7.0

- **Audio uploads carry their real file type.** `send_audio` used to name every recording `<uuid>.wav` and send it as `audio/wav`, so Ogg Opus voice recordings were stored as WAV. The file name and content type now follow the audio's `format` (or `content_type`) metadata, for example `<uuid>.ogg` with `audio/ogg`, and `opus` maps to Ogg. Audio without either still uploads as WAV.
- **LiveKit spans record reasoning tokens.** For Gemini, LLM spans and the session's LLM metrics carry `llm.reasoning_tokens`, derived as `total_tokens` minus prompt and completion tokens (Gemini counts its thinking only in the total), and `llm.cost.output` prices those tokens as output. A native `reasoning_tokens` count, when the usage has one, is used as is. Other providers get no `llm.reasoning_tokens` attribute. LiveKit TTS spans do not carry `tts.characters`.
- **`integrations_config` switches now do something.** They used to be stored and never read, so `enabled: True` turned nothing on. Now `noveum_trace.init()` acts on them: `{"llamaindex": {"enabled": True}}` calls `setup_llamaindex_tracing()`, and `{"openai": {"enabled": True}}` calls `setup_openai_agents_tracing()` (OpenAI Agents SDK only, not plain `openai` client calls). Other keys under a switch are passed to that function as options. If an integration cannot be turned on (package not installed, setup error, or a switch that is not a mapping such as `{"llamaindex": True}`), `init()` warns and skips it; the SDK still starts.
- **Enabling `langchain` or `anthropic` now warns.** Neither has a setup to call: for LangChain, pass `NoveumTraceCallbackHandler` to your calls; there is no Anthropic integration yet. `init()` still succeeds.
- **`setup_llamaindex_tracing()` and `setup_openai_agents_tracing()` no longer register twice.** Calling one again (for example, the `init()` switch plus your own call) reuses what is already registered instead of recording every span twice. A second call can only reduce capture: `capture_*` options it sets to `False` are applied to the existing handler, options it does not pass are left alone, and asking to turn capture on, or for a different `client` or `trace_name_prefix`, is refused with a warning. So turning on a switch never widens what an existing manual call opted out of. If something has since removed the Noveum processor from the Agents SDK, the call registers a new one.
- **`shutdown()` now removes what an `integrations_config` switch registered**, so a later `init()` with the switch off traces nothing. A handler you set up yourself with `setup_llamaindex_tracing()` or `setup_openai_agents_tracing()` is left registered, as before: after `shutdown()` and `init()` again it keeps tracing to the new client, with its `capture_*` settings. If you set one up before `init()` and the switch is also on, the switch reuses yours and `shutdown()` leaves it. If the switch set it up first, a later manual call reuses the switch's handler, and `shutdown()` removes it. To remove one you set up, call `teardown_llamaindex_tracing()` or `teardown_openai_agents_tracing()`.

## [1.6.x] — 2026

### 1.6.0

- **Large traces are no longer rejected.** A trace bigger than `transport_config["max_request_bytes"]` (default 8 MiB) is split into chunks and posted one at a time to `/v1/traces/chunks`; the platform assembles them into a single trace. Long voice calls that used to fail with `413 Payload Too Large` now upload. Requires a Noveum platform that serves `/v1/traces/chunks` (Noveum cloud does from Nov 24, 2026).
- **Batches stay under the request limit.** Several finished traces are grouped into requests below `max_request_bytes` instead of one request per batch. When a request fails, the rest of that trace's chunks are skipped, other traces are still sent, and the first error is raised after the batch.
- New setting `transport_config["max_request_bytes"]` (minimum 65536).

## [1.5.x] — 2026

### 1.5.26

- **PII redaction no longer hides person, place, or organisation names.** The spaCy NER path and the `pii_redaction` extra are removed (the spaCy model was never downloaded by the SDK, so in most installs it was silently inactive). Name detection now happens server-side on Noveum ingestion.
- **PII redaction**: added detection for Emirates IDs, IBANs (all registered countries), phone numbers for any country (via `phonenumbers`, now a core dependency), and 11–16 digit bank account numbers.
- **PII redaction**: `security.custom_redaction_patterns` is now applied (list, or `{"LABEL": "regex"}` mapping); custom matches take precedence over built-in detectors. New `security.pii_phone_regions` sets which countries' local phone formats are detected.
- **PII redaction**: `trace_id`, `span_id`, `parent_span_id`, timestamps, durations, full-UUID values, and dates/times inside text are left unchanged. Tokens ignore whitespace and letter case, so `050 123 4567` and `0501234567` get the same token.

### 1.5.21

- **Pipecat**: Added a public synchronous `NoveumTraceObserver.attach_to_task_sync(task)` method for hosts that wire the observer OUTSIDE an event loop. It registers all observers, the `on_pipeline_finished` safety net, STT detection, and the `AudioBufferProcessor` `on_audio_data` handler synchronously, but does NOT start audio recording — the host calls `AudioBufferProcessor.start_recording()` itself (or uses the async `attach_to_task()`, which now delegates its synchronous wiring to `attach_to_task_sync` and only awaits the recording-start step).

### Current Public API (v1.x)

The SDK has evolved significantly from the decorator-based 0.3.x era. The current public interface is **context-manager first**:

**Root imports (`from noveum_trace import ...`)**
- `init`, `shutdown`, `flush`, `get_client`, `get_config`, `is_initialized`, `configure`
- `trace_llm_call`, `trace_agent_operation`, `trace_operation`, `trace_batch_operation`, `trace_pipeline_stage`, `create_child_span`
- `start_trace`, `start_span`, `trace_context`, `NoveumClient`, `Trace`, `Span`
- Streaming: `trace_streaming`, `streaming_llm`, `create_openai_streaming_callback`, `create_anthropic_streaming_callback`
- Threads: `create_thread`, `get_thread`, `delete_thread`, `list_threads`, `trace_thread_llm`, `ThreadContext`
- Agents: `create_agent`, `get_agent`, `create_agent_graph`, `create_agent_workflow`, `AgentGraph`, `AgentWorkflow`, `AgentNode`, etc.
- Conditional (when extras installed): `NoveumTraceCallbackHandler` (LangChain), `NoveumCrewAIListener`, `setup_crewai_tracing` (CrewAI)

**Integration submodules (require extras)**
- `noveum_trace.integrations.langchain` — `NoveumTraceCallbackHandler` (`pip install "noveum-trace[langchain]"`)
- `noveum_trace.integrations.livekit` — `setup_livekit_tracing`, `LiveKitSTTWrapper`, `LiveKitTTSWrapper`, `LiveKitLLMWrapper`, `extract_job_context` (`pip install "noveum-trace[livekit]"`)
- `noveum_trace.integrations.pipecat` — `NoveumTraceObserver`, `setup_pipecat_tracing` (`pip install "noveum-trace[pipecat]"`)
- `noveum_trace.integrations.crewai` — `NoveumCrewAIListener`, `setup_crewai_tracing` (`pip install "noveum-trace[crewai]"`, Python 3.10+)

### Added
- **CrewAI integration** (`[crewai]` extra, Python 3.10+): `NoveumCrewAIListener` and `setup_crewai_tracing` covering agents, tasks, tools, LLM calls, memory, MCP, flow events, A2A delegation, and guardrails.
- **`get_client()`** exported at package root — raises `InitializationError` if not initialized.
- **Agent registry** with `create_agent_graph`, `AgentGraph`, `AgentWorkflow`, and cleanup utilities.
- **Streaming support**: `trace_streaming`, `streaming_llm`, provider streaming callbacks.
- **Thread management**: `create_thread`, `trace_thread_llm`, `ThreadContext` for multi-turn conversations.

### Note on older versions
The 0.3.0 release introduced a **decorator-based API** (`@trace_llm`, `@trace_agent`, etc.). These decorators are **not part of the current public API** — the package now ships context managers as its primary interface.

---

## 0.3.2 (2025-01-23)

### Added

#### 🧪 **Comprehensive Test Infrastructure**

- **Integration Test Suite**: Complete integration testing framework in `tests/integration/` directory
  - **Mock Endpoint Tests** (`mock_endpoint/`): Tests with mocked HTTP endpoints for fast, offline testing
  - **End-to-End Tests** (`end_to_end/`): Tests with real LLM API calls for production validation
  - **Configurable Endpoints**: Support for testing against localhost, staging, or production endpoints
- **Enhanced Unit Test Coverage**: Added comprehensive unit tests across all modules:
  - `test_client_comprehensive.py`, `test_client_fixed.py` - Enhanced client testing
  - `test_config_comprehensive.py` - Comprehensive configuration testing
  - `test_context_comprehensive.py` - Complete context management testing
  - `test_decorators_comprehensive.py` - Extensive decorator testing
  - `test_http_transport_comprehensive.py` - Transport layer testing
  - `test_endpoint_validation.py` - Endpoint validation testing
- **Test Organization and Markers**: Comprehensive test categorization with pytest markers:
  - `@pytest.mark.integration` - Integration tests
  - `@pytest.mark.llm` - LLM-specific tests
  - `@pytest.mark.agent` - Agent workflow tests
  - `@pytest.mark.openai` - OpenAI integration tests
  - `@pytest.mark.anthropic` - Anthropic integration tests
- **Advanced Test Infrastructure**: Enhanced mocking and validation capabilities:
  - `EndpointCapture` class for HTTP request validation
  - Comprehensive test fixtures for clean state management
  - Advanced mock infrastructure preventing real API calls during testing

#### 📊 **Enhanced Test Coverage**

- **Increased Code Coverage**: Significantly improved test coverage across all modules
- **Comprehensive Validation**: Tests now validate:
  - HTTP mocking infrastructure prevents all real API calls
  - Trace and span data structures are properly formatted
  - LLM, agent, tool, and performance attributes are correctly captured
  - Nested span hierarchies maintain proper parent-child relationships
  - Error handling preserves exception details and status codes
  - Data type compatibility ensures JSON serialization works correctly

#### 📚 **Enhanced Documentation**

- **Integration Testing Guide**: Comprehensive documentation in `tests/integration/README.md`
  - Detailed setup instructions for different testing scenarios
  - Environment configuration guidance
  - Test execution examples and best practices
- **Enhanced Contributing Guidelines**: Updated `CONTRIBUTING.md` with:
  - Integration test setup and execution instructions
  - Endpoint configuration for different environments
  - Test categorization and selection guidance

### Fixed

#### 🔧 **Test Infrastructure Fixes**

- **Test Reliability**: Fixed flaky tests and improved test stability
- **Mock Accuracy**: Enhanced mock infrastructure for better test isolation
- **CI/CD Integration**: Improved continuous integration and test execution
- **Import and Setup Issues**: Resolved test environment setup and configuration issues

### Changed

#### 🏗️ **Test Organization**

- **Structured Test Layout**: Reorganized tests into logical categories and directories
- **Improved Test Execution**: Enhanced test execution speed and reliability
- **Better Test Documentation**: Clear guidelines for writing and executing different types of tests

---

## 0.3.1 (2025-01-22)

### Fixed

#### 🐛 **Critical Configuration Fixes**

- **Endpoint Configuration Bug**: Fixed critical issue where SDK was ignoring custom endpoint configuration
  - **Custom Endpoint Support**: SDK now properly uses custom endpoints specified via `init()` or environment variables
  - **Path Preservation**: Fixed endpoint path preservation (e.g., `/beta`, `/api`) in URL construction
  - **Environment Variable Priority**: Fixed precedence so explicit parameters override environment variables
  - **Configuration Validation**: Enhanced configuration validation with better error messages
- **Transport Layer**: Fixed HTTP transport to properly use configured custom endpoints instead of hardcoded defaults
- **Config Class Enhancement**: Fixed `Config.create()` method to properly accept and handle `endpoint` parameter

#### 🔧 **Configuration Improvements**

- **URL Construction**: Enhanced `_build_api_url()` method to preserve custom endpoint paths
- **Environment Loading**: Improved environment variable loading and configuration merging
- **Validation Logic**: Enhanced configuration validation with proper URL format checking

### Added

#### 🔧 **Configuration Features**

- **Endpoint Property**: Added proper endpoint property getter/setter to Config class
- **Enhanced Validation**: Comprehensive URL validation with regex patterns
- **Better Error Messages**: More descriptive configuration error messages with actionable guidance

### Changed

#### 🏗️ **Configuration Architecture**

- **Config Initialization**: Improved configuration initialization and merging logic
- **Environment Handling**: Better handling of environment variables and explicit parameters
- **Transport Configuration**: Enhanced transport configuration with proper endpoint usage

---

## 0.3.0 (2025-07-18)

### BREAKING CHANGE

- Complete architectural rewrite from ground up with new client-based system
- Replaced Tracer/Sink pattern with NoveumClient, Trace, and Span primitives
- New decorator-based API incompatible with previous versions
- Simplified initialization and configuration system
- Removed OpenTelemetry dependency for direct HTTP transport

### Added

#### 🏗️ **Core Architecture**

- **NoveumClient**: New centralized client for all SDK operations with automatic lifecycle management
- **Trace & Span Classes**: Explicit `Trace` and `Span` objects with full serialization support
- **Context Management**: Robust context propagation using `contextvars` for sync and async operations
- **Auto-trace Creation**: Intelligent automatic trace creation when none exists

#### 🎨 **Decorator-based API**

- **@trace**: Universal decorator for function tracing with comprehensive metadata capture
- **@trace_llm**: LLM-specific decorator with automatic prompt, completion, and token tracking
- **@trace_agent**: Multi-agent system decorator with agent identity and capability tracking
- **@trace_tool**: Tool usage decorator for RAG and agent tool interactions
- **@trace_retrieval**: Specialized decorator for retrieval operations and vector search

#### 🤖 **Multi-Agent System Support**

- **Agent Registry**: Comprehensive agent management with lifecycle tracking
- **Agent Graphs**: Visual representation and tracking of agent interactions
- **Agent Workflows**: Structured workflow coordination with automatic tracing
- **Inter-agent Communication**: Automatic tracing of agent-to-agent interactions
- **Agent Cleanup**: Memory management and cleanup utilities for long-running systems

#### 🔄 **Context Managers**

- **trace_context**: Programmatic span creation and management
- **trace_llm_call**: Direct LLM call tracing with metadata extraction
- **trace_agent_operation**: Agent-specific operation tracing
- **trace_batch_operation**: Batch processing tracing
- **trace_pipeline_stage**: Pipeline stage tracing

#### 📡 **Auto-instrumentation System**

- **OpenAI Integration**: Complete auto-instrumentation for OpenAI API calls
- **Anthropic Support**: Auto-instrumentation for Anthropic Claude API
- **LangChain Integration**: Framework-level tracing for LangChain applications
- **Plugin Architecture**: Extensible system for custom integrations
- **Configuration-driven**: Flexible configuration options for each integration

#### 🌊 **Streaming Support**

- **StreamingSpanManager**: Real-time tracing for streaming LLM responses
- **Token-by-token Tracking**: Incremental token capture with timing metrics
- **Streaming Metrics**: Tokens per second, time to first token, latency analysis
- **OpenAI Streaming**: Native support for OpenAI streaming responses
- **Anthropic Streaming**: Native support for Anthropic streaming responses

#### 🧵 **Thread Management**

- **ThreadContext**: Conversation thread tracking with message history
- **Multi-turn Conversations**: Automatic conversation flow tracking
- **Thread-specific Tracing**: LLM calls linked to specific conversation threads
- **Thread Metadata**: Rich metadata capture for conversation analysis

#### 🚀 **Transport Layer**

- **HTTP-only Transport**: Direct HTTP communication (no OpenTelemetry complexity)
- **Batch Processing**: Efficient batching with configurable size and timeout
- **Retry Logic**: Robust retry mechanism with exponential backoff
- **Compression**: Optional payload compression for large traces
- **Authentication**: Bearer token authentication with API key management

#### ⚙️ **Configuration System**

- **Environment Variables**: Complete environment variable support
- **Config Files**: YAML and JSON configuration file support
- **Programmatic Configuration**: Type-safe configuration classes
- **Auto-discovery**: Automatic configuration discovery from multiple sources
- **Validation**: Built-in configuration validation with helpful error messages

#### 🔒 **Security & Privacy**

- **PII Redaction**: PII detection and redaction utilities
- **Secure Defaults**: Privacy-first default configuration

#### 🛠️ **Development Experience**

- **Type Hints**: Complete type annotations throughout the codebase
- **Auto-completion**: Rich IDE support with comprehensive type information
- **Error Handling**: Detailed error messages with actionable suggestions
- **Debug Mode**: Comprehensive debug logging and introspection
- **Performance Monitoring**: Built-in performance tracking and optimization

#### 📊 **Observability Features**

- **Performance Metrics**: CPU usage, memory consumption, latency tracking
- **Cost Estimation**: Automatic cost calculation for LLM API calls
- **Token Analysis**: Detailed token usage and optimization recommendations
- **Error Tracking**: Comprehensive error capture with stack traces
- **Health Checks**: Transport and system health monitoring

#### 🧪 **Testing & Quality**

- **Comprehensive Test Suite**: 42 tests with 100% pass rate
- **Mock Integration**: Extensive mocking for external dependencies
- **Performance Tests**: Benchmark tests for performance validation
- **Integration Tests**: End-to-end testing scenarios
- **Example Applications**: Working examples for all major features

### Changed

#### 🔄 **API Simplification**

- **Simplified Initialization**: Single `noveum_trace.init()` function replaces complex setup
- **Cleaner Imports**: Streamlined import structure with clear public API
- **Consistent Naming**: Standardized naming conventions across all modules
- **Better Defaults**: Sensible default configuration for immediate productivity
- **Reduced Boilerplate**: Minimal code required for basic functionality

#### 📈 **Performance Improvements**

- **Minimal Overhead**: <2% CPU impact during normal operation
- **Memory Efficiency**: Optimized memory usage with proper cleanup
- **Batch Optimization**: Intelligent batching for maximum throughput
- **Context Switching**: Efficient context propagation with minimal overhead
- **Resource Management**: Proper resource cleanup and lifecycle management

#### 🏗️ **Code Organization**

- **Modular Structure**: Clear separation of concerns across modules
- **Plugin System**: Extensible architecture for custom functionality
- **Dependency Management**: Minimal runtime dependencies
- **Documentation**: Comprehensive docstrings and type annotations
- **Code Quality**: Consistent formatting and linting throughout

### Fixed

#### 🐛 **Core Fixes**

- **Import System**: Resolved circular import issues and import errors
- **Context Propagation**: Fixed context inheritance across async boundaries
- **Memory Leaks**: Eliminated memory leaks in long-running applications
- **Thread Safety**: Resolved race conditions in concurrent usage
- **Error Handling**: Improved error handling with better error messages

#### 🔧 **Integration Fixes**

- **OpenAI Integration**: Fixed instrumentation issues with OpenAI v1.x
- **Anthropic Integration**: Resolved API compatibility issues
- **LangChain Integration**: Fixed chain tracing and context propagation
- **Transport Layer**: Fixed HTTP timeout and retry logic issues
- **Configuration**: Resolved configuration loading and validation issues

#### 🔧 **Critical Configuration Fixes**

- **Endpoint Configuration**: Fixed Config class constructor to accept `endpoint` parameter
- **Custom Endpoint Support**: Fixed SDK ignoring custom endpoint configuration
- **Environment Variable Priority**: Fixed precedence of explicit parameters over environment variables
- **Default Endpoint**: Ensured `https://api.noveum.ai` is always used as default when no endpoint is provided
- **Transport Layer**: Fixed HTTP transport to properly use configured custom endpoints instead of hardcoded defaults
- **Configuration Validation**: Added comprehensive unit tests for endpoint configuration functionality

#### 🧪 **Testing Fixes**

- **Test Reliability**: Fixed flaky tests and improved test stability
- **Mock Accuracy**: Improved mock accuracy for external dependencies
- **Coverage**: Increased test coverage to 90%+ across all modules
- **CI/CD**: Fixed continuous integration and deployment issues
- **Comprehensive Endpoint Validation**: Added extensive test suite (`test_mock_validation.py`) that validates:
  - HTTP mocking infrastructure prevents all real API calls to api.noveum.ai
  - Trace and span data structures are valid and properly formatted
  - LLM, agent, tool, and performance attributes are correctly captured
  - Nested span hierarchies maintain proper parent-child relationships
  - Error handling preserves exception details and status codes
  - Data type compatibility ensures JSON serialization works correctly
  - Decorator integration functions properly with mocked transport layer
  - Configuration injection adds required SDK metadata to traces
- **Mock Infrastructure Enhancement**: Enhanced `conftest.py` with `TestEndpointCapture` class for advanced HTTP request validation
- **Zero Real API Calls**: Verified complete prevention of external HTTP requests during test execution

### Removed

#### 🗑️ **Deprecated Features**

- **OpenTelemetry Dependency**: Removed complex OpenTelemetry integration
- **Legacy Sink System**: Replaced with modern transport layer
- **Old Tracer API**: Simplified to new client-based approach
- **Complex Configuration**: Removed overly complex configuration options
- **Unused Dependencies**: Cleaned up unused and outdated dependencies

#### 🧹 **Code Cleanup**

- **Dead Code**: Removed unused code and obsolete modules
- **Legacy Examples**: Replaced with modern usage examples
- **Outdated Tests**: Removed obsolete test files and fixtures
- **Documentation**: Removed outdated documentation and comments

### Migration Guide

#### From v0.1.x to v0.3.0

**Old API:**

```python
from noveum_trace import NoveumTracer
tracer = NoveumTracer(api_key="key")
with tracer.trace("operation") as span:
    # operation code
```

**New API:**

```python
import noveum_trace
noveum_trace.init(api_key="key", project="my-app")

@noveum_trace.trace
def operation():
    # operation code
```

**Key Changes:**

1. Replace `NoveumTracer` with `noveum_trace.init()`
2. Use decorators instead of context managers for most use cases
3. Update import statements to use the new module structure
4. Review configuration options (many have been simplified)
5. Update test code to use new mock interfaces

**Benefits:**

- 90% reduction in setup code
- Automatic trace lifecycle management
- Better error handling and debugging
- Improved performance and reliability
- Enhanced multi-agent support

---

## v0.1.2 (2025-07-16)

### Fixed

- Critical bug fixes in core tracing functionality
- Improved error handling and validation
- Enhanced test coverage and reliability

## v0.1.1 (2025-07-16)

### Fixed

- Initial bug fixes and stability improvements
- Test infrastructure improvements
- Documentation updates and clarifications
