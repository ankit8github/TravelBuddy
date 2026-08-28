"""Tests for utils/instrumentation.py - the per-request metrics counters
added so the deterministic-pipeline restructuring could be benchmarked
against the old ReAct-only behavior with real numbers (LLM calls, tool
calls, 429s, retries, latency), not claimed improvements.
"""

import logging

from utils.instrumentation import (
    MetricsCallbackHandler,
    _RateLimitLogHandler,
    current_metrics,
    install_rate_limit_instrumentation,
    track_metrics,
)


def test_current_metrics_is_none_outside_any_tracked_request():
    assert current_metrics() is None


def test_track_metrics_exposes_the_metrics_object_for_the_duration():
    with track_metrics("req-1", path="deterministic") as m:
        assert current_metrics() is m
        assert m.request_id == "req-1"
        assert m.path == "deterministic"
    assert current_metrics() is None  # cleared after the block exits


def test_track_metrics_records_latency():
    with track_metrics("req-2") as m:
        pass
    assert m.latency_ms >= 0.0


def test_metrics_fields_can_be_incremented_during_the_tracked_block():
    with track_metrics("req-3") as m:
        m.llm_calls += 1
        m.tool_calls += 3
        m.replan_attempts += 1
    assert m.llm_calls == 1
    assert m.tool_calls == 3
    assert m.replan_attempts == 1


def test_as_log_fields_returns_a_plain_dict():
    with track_metrics("req-4", path="react") as m:
        m.provider_used = "groq"
    fields = m.as_log_fields()
    assert fields["path"] == "react"
    assert fields["provider_used"] == "groq"
    assert "latency_ms" in fields


def test_rate_limit_handler_counts_429_and_retry_lines_for_the_active_request():
    handler = _RateLimitLogHandler()
    logger = logging.getLogger("test.travelbuddy.ratelimit")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        with track_metrics("req-5") as m:
            logger.info('HTTP Request: POST https://api.groq.com/... "HTTP/1.1 429 Too Many Requests"')
            logger.info("Retrying request to /openai/v1/chat/completions in 14.000000 seconds")
            logger.info('HTTP Request: POST https://api.groq.com/... "HTTP/1.1 200 OK"')
        assert m.http_429_count == 1
        assert m.retry_count == 1
    finally:
        logger.removeHandler(handler)


def test_rate_limit_handler_does_nothing_outside_a_tracked_request():
    # No track_metrics() context active - must not raise, must not attribute
    # the log line to some stale/previous request.
    handler = _RateLimitLogHandler()
    record = logging.LogRecord(
        name="test", level=logging.INFO, pathname=__file__, lineno=1,
        msg="HTTP/1.1 429 Too Many Requests", args=(), exc_info=None,
    )
    handler.emit(record)  # should not raise


def test_rate_limit_handler_never_raises_even_on_malformed_records():
    handler = _RateLimitLogHandler()
    with track_metrics("req-6"):
        bad_record = logging.LogRecord(
            name="test", level=logging.INFO, pathname=__file__, lineno=1,
            msg="%d", args=("not-an-int",), exc_info=None,  # will raise inside getMessage()
        )
        handler.emit(bad_record)  # must swallow the error, not propagate


def test_install_rate_limit_instrumentation_is_idempotent():
    install_rate_limit_instrumentation()
    first_count = len(logging.getLogger("httpx").handlers)
    install_rate_limit_instrumentation()
    second_count = len(logging.getLogger("httpx").handlers)
    assert first_count == second_count  # calling twice must not double-attach


def test_metrics_callback_handler_counts_llm_and_tool_starts():
    assert MetricsCallbackHandler is not None
    handler = MetricsCallbackHandler()
    with track_metrics("req-7") as m:
        handler.on_chat_model_start(serialized={}, messages=[])
        handler.on_tool_start(serialized={}, input_str="{}")
        handler.on_tool_start(serialized={}, input_str="{}")
    assert m.llm_calls == 1
    assert m.tool_calls == 2


def test_concurrent_requests_on_different_threads_do_not_cross_contaminate():
    import threading

    results = {}

    def worker(name):
        with track_metrics(name) as m:
            m.llm_calls += 1
            # A second, nested-in-time but different-thread block must not
            # see or affect this thread's counters.
            results[name] = m

    threads = [threading.Thread(target=worker, args=(f"req-{i}",)) for i in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    for name, m in results.items():
        assert m.llm_calls == 1
        assert m.request_id == name
