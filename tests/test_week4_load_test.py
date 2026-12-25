import pytest

from week1_async_agent.load_test import RequestSample, percentile, summarize_results


def test_percentile_nearest_rank_and_bounds() -> None:
    assert percentile([], 95) == 0.0
    data = [10.0, 50.0, 20.0, 40.0, 30.0]
    assert percentile(data, 50) == 30.0
    assert percentile(data, 95) == 50.0
    assert percentile(data, 100) == 50.0

    with pytest.raises(ValueError):
        percentile(data, 0)
    with pytest.raises(ValueError):
        percentile(data, 101)


def test_summarize_results_aggregates_statuses_errors_and_rps() -> None:
    samples = [
        RequestSample(status_code=200, latency_ms=10.0),
        RequestSample(status_code=200, latency_ms=20.0),
        RequestSample(status_code=409, latency_ms=5.0),
        RequestSample(status_code=500, latency_ms=100.0),
        RequestSample(status_code=0, latency_ms=50.0, error="timeout"),
    ]
    summary = summarize_results("test", samples, concurrency=5, wall_time_ms=500.0)

    assert summary.total_requests == 5
    assert summary.rps == 10.0
    assert summary.status_counts == {200: 2, 409: 1, 500: 1, 0: 1}
    assert summary.error_count == 2
    assert summary.p50_ms == 20.0
    assert summary.p95_ms == 100.0
    assert summary.max_ms == 100.0
