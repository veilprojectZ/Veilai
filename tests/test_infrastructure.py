# VEIL_TESTS_MANAGED_FILE
from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import threading
import time
import unittest
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from veilai.infrastructure import (
    ComponentShutdownError,
    ComponentStartupError,
    ComponentState,
    ErrorCode,
    ErrorInfo,
    EventJournal,
    HealthCheck,
    HealthReport,
    HealthStatus,
    HttpProbe,
    InfrastructureHub,
    InstrumentedVEIL,
    LifecycleManager,
    LifecycleStateError,
    LifecycleStep,
    MetricsRegistry,
    OperationResult,
    ProjectAuditor,
    RequestContext,
    RuntimeHealthService,
    SecretRedactionFilter,
    configure_logging,
    current_request_context,
    error_from_exception,
    json_safe,
    request_scope,
)


class ContractTests(unittest.TestCase):
    def test_operation_success_envelope(self):
        result = OperationResult.success({"answer": 42}, warnings=("minor",))
        payload = result.to_dict()
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["data"]["answer"], 42)
        self.assertEqual(payload["warnings"], ["minor"])
        self.assertIsNone(payload["error"])

    def test_operation_failure_requires_error(self):
        with self.assertRaises(ValueError):
            OperationResult(ok=False)

    def test_success_cannot_have_error(self):
        error = ErrorInfo(code=ErrorCode.UNKNOWN, message="no")
        with self.assertRaises(ValueError):
            OperationResult(ok=True, error=error)

    def test_error_info_hides_traceback_by_default(self):
        try:
            raise RuntimeError("controlled failure")
        except RuntimeError as exc:
            error = error_from_exception(exc, include_traceback=True)
        self.assertNotIn("traceback", error.to_dict())
        self.assertIn("traceback", error.to_dict(include_traceback=True))
        self.assertEqual(error.exception_type, "RuntimeError")

    def test_request_context_session_copy_keeps_request_id(self):
        original = RequestContext(source="test")
        copied = original.with_session("session-1")
        self.assertEqual(original.request_id, copied.request_id)
        self.assertEqual(copied.session_id, "session-1")
        self.assertEqual(copied.source, "test")

    def test_request_context_scope_restores_previous(self):
        self.assertIsNone(current_request_context())
        outer = RequestContext(source="outer")
        with request_scope(outer):
            self.assertEqual(current_request_context().request_id, outer.request_id)
            with request_scope(source="inner") as inner:
                self.assertEqual(current_request_context().request_id, inner.request_id)
            self.assertEqual(current_request_context().request_id, outer.request_id)
        self.assertIsNone(current_request_context())

    def test_json_safe_handles_common_values(self):
        payload = json_safe({"path": Path("/tmp/model.gguf"), "state": ComponentState.READY,
                             "values": (1, 2), "not_finite": math.inf})
        self.assertEqual(payload["path"], "/tmp/model.gguf")
        self.assertEqual(payload["state"], "ready")
        self.assertEqual(payload["values"], [1, 2])
        self.assertEqual(payload["not_finite"], "inf")

    def test_health_report_aggregation(self):
        healthy = HealthCheck("database", HealthStatus.HEALTHY, "ok")
        degraded = HealthCheck("server", HealthStatus.DEGRADED, "not running")
        report = HealthReport.from_checks([healthy, degraded])
        self.assertEqual(report.status, HealthStatus.DEGRADED)
        self.assertEqual(report.to_dict()["summary"]["healthy"], 1)

    def test_empty_health_report_is_unhealthy(self):
        report = HealthReport.from_checks([])
        self.assertEqual(report.status, HealthStatus.UNHEALTHY)


class MetricsTests(unittest.TestCase):
    def test_counter_increments(self):
        metrics = MetricsRegistry()
        self.assertEqual(metrics.increment("requests"), 1)
        self.assertEqual(metrics.increment("requests", 2), 3)
        self.assertEqual(metrics.snapshot()["counters"][0]["value"], 3)

    def test_counter_rejects_negative_increment(self):
        metrics = MetricsRegistry()
        with self.assertRaises(ValueError):
            metrics.increment("requests", -1)

    def test_gauge_overwrites_value(self):
        metrics = MetricsRegistry()
        metrics.set_gauge("active", 2)
        metrics.set_gauge("active", 4)
        self.assertEqual(metrics.snapshot()["gauges"][0]["value"], 4)

    def test_observation_statistics(self):
        metrics = MetricsRegistry()
        metrics.observe("latency", 0.2)
        metrics.observe("latency", 0.4)
        item = metrics.snapshot()["observations"][0]
        self.assertEqual(item["count"], 2)
        self.assertAlmostEqual(item["mean"], 0.3)

    def test_observation_rejects_nan(self):
        metrics = MetricsRegistry()
        with self.assertRaises(ValueError):
            metrics.observe("latency", float("nan"))

    def test_measure_records_even_on_exception(self):
        metrics = MetricsRegistry()
        with self.assertRaises(RuntimeError):
            with metrics.measure("operation"):
                raise RuntimeError("test")
        self.assertEqual(metrics.snapshot()["observations"][0]["count"], 1)

    def test_labels_are_stable(self):
        metrics = MetricsRegistry()
        metrics.increment("requests", labels={"route": "/chat", "method": "POST"})
        metrics.increment("requests", labels={"method": "POST", "route": "/chat"})
        self.assertEqual(len(metrics.snapshot()["counters"]), 1)

    def test_registry_reset(self):
        metrics = MetricsRegistry()
        metrics.increment("requests")
        metrics.set_gauge("active", 1)
        metrics.observe("latency", 0.1)
        metrics.reset()
        snapshot = metrics.snapshot()
        self.assertEqual(snapshot["counters"], [])
        self.assertEqual(snapshot["gauges"], [])
        self.assertEqual(snapshot["observations"], [])


class EventAndLoggingTests(unittest.TestCase):
    def test_event_journal_is_bounded(self):
        journal = EventJournal(capacity=2)
        journal.emit("one")
        journal.emit("two")
        journal.emit("three")
        names = [item["name"] for item in journal.snapshot()]
        self.assertEqual(names, ["two", "three"])

    def test_event_captures_request_id(self):
        journal = EventJournal()
        context = RequestContext(source="unit-test")
        with request_scope(context):
            event = journal.emit("test.event")
        self.assertEqual(event.request_id, context.request_id)

    def test_redaction_filter_redacts_secrets(self):
        record = logging.LogRecord("test", logging.INFO, "x.py", 1,
                                   "api_key=supersecret token=abc123", (), None)
        accepted = SecretRedactionFilter().filter(record)
        self.assertTrue(accepted)
        self.assertNotIn("supersecret", record.getMessage())
        self.assertNotIn("abc123", record.getMessage())
        self.assertIn("[REDACTED]", record.getMessage())

    def test_configure_logging_does_not_duplicate_handler(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = configure_logging(directory)
            before = len(logger.handlers)
            configure_logging(directory)
            self.assertEqual(len(logger.handlers), before)
            self.assertTrue((Path(directory) / "veil.jsonl").exists() or before >= 1)


class LifecycleTests(unittest.TestCase):
    def test_start_and_stop_order(self):
        calls = []
        manager = LifecycleManager()
        manager.register(LifecycleStep("first", lambda: calls.append("start-1"), lambda: calls.append("stop-1")))
        manager.register(LifecycleStep("second", lambda: calls.append("start-2"), lambda: calls.append("stop-2")))
        result = manager.start()
        self.assertTrue(result.ok)
        self.assertEqual(manager.state, ComponentState.READY)
        manager.stop()
        self.assertEqual(calls, ["start-1", "start-2", "stop-2", "stop-1"])
        self.assertEqual(manager.state, ComponentState.STOPPED)

    def test_start_is_idempotent_when_ready(self):
        calls = []
        manager = LifecycleManager()
        manager.register(LifecycleStep("only", lambda: calls.append("start"), lambda: calls.append("stop")))
        manager.start()
        result = manager.start()
        self.assertTrue(result.data["already_started"])
        self.assertEqual(calls, ["start"])
        manager.stop()

    def test_critical_failure_rolls_back_started_components(self):
        calls = []
        manager = LifecycleManager()
        manager.register(LifecycleStep("database", lambda: calls.append("db-start"), lambda: calls.append("db-stop")))
        def fail():
            calls.append("model-start")
            raise RuntimeError("model unavailable")
        manager.register(LifecycleStep("model", fail, lambda: calls.append("model-stop")))
        with self.assertRaises(ComponentStartupError):
            manager.start()
        self.assertEqual(calls, ["db-start", "model-start", "model-stop", "db-stop"])
        self.assertEqual(manager.state, ComponentState.FAILED)

    def test_optional_failure_does_not_abort_startup(self):
        manager = LifecycleManager()
        def optional_failure():
            raise RuntimeError("optional service unavailable")
        manager.register(LifecycleStep("optional", optional_failure, lambda: None, critical=False))
        manager.register(LifecycleStep("required", lambda: None, lambda: None))
        result = manager.start()
        self.assertTrue(result.ok)
        self.assertTrue(manager.is_ready)
        self.assertEqual(len(result.data["optional_failures"]), 1)
        manager.stop()

    def test_stop_continues_after_component_stop_failure(self):
        calls = []
        manager = LifecycleManager()
        manager.register(LifecycleStep("first", lambda: None, lambda: calls.append("first")))
        def bad_stop():
            calls.append("second")
            raise RuntimeError("shutdown problem")
        manager.register(LifecycleStep("second", lambda: None, bad_stop))
        manager.start()
        with self.assertRaises(ComponentShutdownError):
            manager.stop()
        self.assertEqual(calls, ["second", "first"])
        self.assertEqual(manager.state, ComponentState.FAILED)

    def test_stop_can_return_errors_without_raising(self):
        manager = LifecycleManager()
        manager.register(LifecycleStep("bad", lambda: None, lambda: (_ for _ in ()).throw(RuntimeError("bad"))))
        manager.start()
        result = manager.stop(raise_on_error=False)
        self.assertTrue(result.ok)
        self.assertTrue(result.warnings)

    def test_register_rejects_duplicate_names(self):
        manager = LifecycleManager()
        manager.register(LifecycleStep("x", lambda: None, lambda: None))
        with self.assertRaises(ValueError):
            manager.register(LifecycleStep("x", lambda: None, lambda: None))

    def test_register_rejects_mutation_while_ready(self):
        manager = LifecycleManager()
        manager.start()
        with self.assertRaises(LifecycleStateError):
            manager.register(LifecycleStep("x", lambda: None, lambda: None))
        manager.stop()

    def test_reset_after_failure(self):
        manager = LifecycleManager()
        manager.register(LifecycleStep("bad", lambda: (_ for _ in ()).throw(RuntimeError("x")), lambda: None))
        with self.assertRaises(ComponentStartupError):
            manager.start()
        manager.reset()
        self.assertEqual(manager.state, ComponentState.NEW)

    def test_wait_for_state(self):
        manager = LifecycleManager()
        self.assertFalse(manager.wait_for_state(ComponentState.READY, timeout=0.01))
        manager.start()
        self.assertTrue(manager.wait_for_state(ComponentState.READY, timeout=0.01))
        manager.stop()

    def test_register_component_adapter(self):
        class Component:
            def __init__(self):
                self.started = False
            def start(self):
                self.started = True
            def close(self):
                self.started = False
        component = Component()
        manager = LifecycleManager()
        manager.register_component("component", component)
        manager.start()
        self.assertTrue(component.started)
        manager.stop()
        self.assertFalse(component.started)


class HttpProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                body = b'{"status":"ok"}'
                self.send_response(200 if self.path == "/health" else 404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            def log_message(self, *args):
                pass
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def test_http_probe_healthy_endpoint(self):
        result = HttpProbe().check(self.base_url + "/health")
        self.assertEqual(result.status, HealthStatus.HEALTHY)
        self.assertEqual(result.details["status_code"], 200)

    def test_http_probe_non_success_endpoint(self):
        result = HttpProbe().check(self.base_url + "/missing")
        self.assertEqual(result.status, HealthStatus.UNHEALTHY)
        self.assertEqual(result.details["status_code"], 404)

    def test_http_probe_json(self):
        status, payload = HttpProbe().json(self.base_url + "/health")
        self.assertEqual(status, 200)
        self.assertEqual(payload["status"], "ok")

    def test_http_probe_rejects_invalid_limits(self):
        with self.assertRaises(ValueError):
            HttpProbe(timeout=0)
        with self.assertRaises(ValueError):
            HttpProbe(max_response_bytes=0)


class HealthServiceTests(unittest.TestCase):
    def test_health_service_checks_model_and_server_without_starting_it(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.gguf"
            model.write_bytes(b"GGUF-test")
            config = SimpleNamespace(
                model=SimpleNamespace(path=model),
                server=SimpleNamespace(base_url="http://127.0.0.1:1"),
            )
            manager = SimpleNamespace(_resolve_server_binary=lambda: Path(os.sys.executable))
            service = RuntimeHealthService(config, model_manager=manager)
            report = service.run(require_server=False)
            checks = {item.name: item for item in report.checks}
            self.assertEqual(checks["model_file"].status, HealthStatus.HEALTHY)
            self.assertEqual(checks["llama_server_binary"].status, HealthStatus.HEALTHY)
            self.assertEqual(checks["llama_server"].status, HealthStatus.UNKNOWN)

    def test_health_service_detects_missing_model(self):
        with tempfile.TemporaryDirectory() as directory:
            config = SimpleNamespace(
                model=SimpleNamespace(path=Path(directory) / "missing.gguf"),
                server=SimpleNamespace(base_url="http://127.0.0.1:1"),
            )
            service = RuntimeHealthService(config)
            checks = {item.name: item for item in service.run().checks}
            self.assertEqual(checks["model_file"].status, HealthStatus.UNHEALTHY)

    def test_model_inventory_does_not_require_exact_filename_match(self):
        class FakeProbe:
            def json(self, url):
                return 200, {"data": [{"id": "local-model"}]}
        with tempfile.TemporaryDirectory() as directory:
            config = SimpleNamespace(
                model=SimpleNamespace(path=Path(directory) / "different-name.gguf"),
                server=SimpleNamespace(base_url="http://127.0.0.1:8080"),
            )
            service = RuntimeHealthService(config, probe=FakeProbe())
            result = service.model_inventory()
            self.assertTrue(result["available"])
            self.assertEqual(result["models"][0]["id"], "local-model")


class DiagnosticsTests(unittest.TestCase):
    def test_project_auditor_finds_syntax_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "main.py").write_text("def broken(:\n    pass\n", encoding="utf-8")
            report = ProjectAuditor(root, required_files=()).scan()
            self.assertFalse(report.passed)
            self.assertEqual(report.findings[0].code, "PYTHON_SYNTAX_ERROR")

    def test_project_auditor_checks_required_files(self):
        with tempfile.TemporaryDirectory() as directory:
            report = ProjectAuditor(directory, required_files=("api.py",)).scan()
            self.assertFalse(report.passed)
            self.assertEqual(report.findings[0].code, "REQUIRED_FILE_MISSING")

    def test_project_auditor_resolves_valid_relative_import(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "__init__.py").write_text("", encoding="utf-8")
            (root / "base.py").write_text("VALUE = 1\n", encoding="utf-8")
            (root / "entry.py").write_text("from .base import VALUE\n", encoding="utf-8")
            report = ProjectAuditor(root, required_files=()).scan()
            self.assertTrue(report.passed, report.to_dict())

    def test_project_auditor_detects_invalid_relative_import(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "__init__.py").write_text("", encoding="utf-8")
            (root / "entry.py").write_text("from .missing import VALUE\n", encoding="utf-8")
            report = ProjectAuditor(root, required_files=()).scan()
            self.assertFalse(report.passed)
            self.assertTrue(any(item.code == "IMPORT_TARGET_MISSING" for item in report.findings))

    def test_project_auditor_reports_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            info = ProjectAuditor(directory, required_files=()).environment_report()
            self.assertIn("python", info)
            self.assertIn("platform", info)


class IntegrationHubTests(unittest.TestCase):
    def _config(self, directory):
        model = Path(directory) / "test.gguf"
        model.write_bytes(b"GGUF")
        return SimpleNamespace(
            model=SimpleNamespace(path=model),
            server=SimpleNamespace(base_url="http://127.0.0.1:1"),
            storage=SimpleNamespace(log_dir=Path(directory) / "logs"),
        )

    def test_operation_tracks_success_and_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            hub = InfrastructureHub(config=self._config(directory))
            with hub.operation("chat"):
                pass
            with self.assertRaises(RuntimeError):
                with hub.operation("chat"):
                    raise RuntimeError("no")
            counters = hub.metrics_snapshot()["counters"]
            indexed = {(x["name"], tuple(sorted(x["labels"].items()))): x["value"] for x in counters}
            self.assertEqual(indexed[("veil.operations.started", (("operation", "chat"),))], 2)
            self.assertEqual(indexed[("veil.operations.failed", (("operation", "chat"),))], 1)
            hub.close()


    def test_instrumented_proxy_tracks_chat_and_delegates_attributes(self):
        class FakeMemory:
            active_session_id = "session-42"
        class FakeVEIL:
            def __init__(self):
                self.config = SimpleNamespace(
                    model=SimpleNamespace(path=Path("/missing/model.gguf")),
                    server=SimpleNamespace(base_url="http://127.0.0.1:1"),
                    storage=SimpleNamespace(log_dir=Path(tempfile.gettempdir()) / "veil-test-logs"),
                )
                self._memory = FakeMemory()
                self.value = 7
            def chat(self, prompt):
                return "echo:" + prompt
        original = FakeVEIL()
        proxy = InstrumentedVEIL(original)
        self.assertEqual(proxy.chat("hello"), "echo:hello")
        self.assertEqual(proxy.value, 7)
        counters = proxy.hub.metrics_snapshot()["counters"]
        self.assertTrue(any(item["name"] == "veil.operations.succeeded" for item in counters))
        proxy.close()

    def test_instrumented_proxy_stream_records_completion(self):
        class FakeVEIL:
            config = SimpleNamespace(
                model=SimpleNamespace(path=Path("/missing/model.gguf")),
                server=SimpleNamespace(base_url="http://127.0.0.1:1"),
                storage=SimpleNamespace(log_dir=Path(tempfile.gettempdir()) / "veil-test-logs"),
            )
            _memory = None
            def stream(self, prompt):
                yield "one"
                yield "two"
        proxy = InstrumentedVEIL(FakeVEIL())
        self.assertEqual(list(proxy.stream("hello")), ["one", "two"])
        counters = proxy.hub.metrics_snapshot()["counters"]
        self.assertTrue(any(item["name"] == "veil.operations.succeeded" for item in counters))
        proxy.close()

    def test_hub_close_does_not_stop_model_manager(self):
        class Manager:
            def __init__(self):
                self.stopped = False
            def stop(self):
                self.stopped = True
        with tempfile.TemporaryDirectory() as directory:
            manager = Manager()
            hub = InfrastructureHub(config=self._config(directory), model_manager=manager)
            hub.close()
            self.assertFalse(manager.stopped)

    def test_hub_rejects_operations_after_close(self):
        with tempfile.TemporaryDirectory() as directory:
            hub = InfrastructureHub(config=self._config(directory))
            hub.close()
            with self.assertRaises(RuntimeError):
                with hub.operation("chat"):
                    pass

    def test_hub_project_report_requires_project_root(self):
        with tempfile.TemporaryDirectory() as directory:
            hub = InfrastructureHub(config=self._config(directory))
            with self.assertRaises(RuntimeError):
                hub.project_report()
            hub.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
