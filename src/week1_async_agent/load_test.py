import argparse
import asyncio
import math
import time
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import httpx


@dataclass(frozen=True, slots=True)
class RequestSample:
    status_code: int
    latency_ms: float
    error: str | None = None


@dataclass(frozen=True, slots=True)
class LoadSummary:
    scenario: str
    total_requests: int
    concurrency: int
    wall_time_ms: float
    rps: float
    status_counts: dict[int, int]
    error_count: int
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float


def percentile(values: Sequence[float], pct: float) -> float:
    """Compute the nearest-rank percentile (0 < pct <= 100) from latency samples."""
    if not values:
        return 0.0
    if not (0 < pct <= 100):
        raise ValueError("pct must be between 0 and 100")
    sorted_vals = sorted(values)
    idx = max(0, math.ceil((pct / 100.0) * len(sorted_vals)) - 1)
    return round(sorted_vals[idx], 2)


def summarize_results(
    scenario: str,
    samples: Sequence[RequestSample],
    *,
    concurrency: int,
    wall_time_ms: float,
) -> LoadSummary:
    """Aggregate per-request samples into throughput, status counts, and latency percentiles."""
    status_counts = dict(Counter(s.status_code for s in samples))
    error_count = sum(1 for s in samples if s.error is not None or s.status_code >= 500)
    latencies = [s.latency_ms for s in samples]
    p50 = percentile(latencies, 50)
    p95 = percentile(latencies, 95)
    p99 = percentile(latencies, 99)
    max_latency = max(latencies) if latencies else 0.0
    rps = round(len(samples) / (wall_time_ms / 1000.0), 2) if wall_time_ms > 0 else 0.0
    return LoadSummary(
        scenario=scenario,
        total_requests=len(samples),
        concurrency=concurrency,
        wall_time_ms=wall_time_ms,
        rps=rps,
        status_counts=status_counts,
        error_count=error_count,
        p50_ms=p50,
        p95_ms=p95,
        p99_ms=p99,
        max_ms=max_latency,
    )


async def _run_burst(
    client: httpx.AsyncClient,
    *,
    scenario: str,
    method: str,
    path: str,
    total_requests: int,
    concurrency: int,
    json_body: dict[str, str] | None = None,
) -> LoadSummary:
    sem = asyncio.Semaphore(concurrency)

    async def _one(i: int) -> RequestSample:
        async with sem:
            started = time.perf_counter()
            try:
                resp = await client.request(
                    method,
                    path,
                    json=json_body,
                    headers={"X-Request-ID": f"load-{scenario}-{i}"},
                )
                return RequestSample(
                    status_code=resp.status_code,
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                )
            except Exception as exc:
                return RequestSample(
                    status_code=0,
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                    error=str(exc),
                )

    wall_start = time.perf_counter()
    samples = await asyncio.gather(*(_one(i) for i in range(total_requests)))
    wall_ms = (time.perf_counter() - wall_start) * 1000.0
    return summarize_results(
        scenario,
        samples,
        concurrency=concurrency,
        wall_time_ms=wall_ms,
    )


def _print_summary(s: LoadSummary) -> None:
    print(
        f"[{s.scenario}] n={s.total_requests} conc={s.concurrency} "
        f"rps={s.rps:.1f} statuses={s.status_counts} errors={s.error_count} | "
        f"p50={s.p50_ms}ms p95={s.p95_ms}ms p99={s.p99_ms}ms max={s.max_ms}ms"
    )


async def run_suite(base_url: str, *, include_lock_test: bool = True) -> None:
    limits = httpx.Limits(max_connections=100, max_keepalive_connections=50)
    async with httpx.AsyncClient(base_url=base_url, timeout=60.0, limits=limits) as client:
        # 1. Event-loop liveness baseline (zero DB)
        health = await _run_burst(
            client,
            scenario="health-liveness",
            method="GET",
            path="/health",
            total_requests=200,
            concurrency=50,
        )
        _print_summary(health)

        # 2. Postgres AsyncConnectionPool pressure (50 concurrent callers > pool max_size)
        ready = await _run_burst(
            client,
            scenario="ready-db-pool",
            method="GET",
            path="/ready",
            total_requests=200,
            concurrency=50,
        )
        _print_summary(ready)

        # 3. Same-thread advisory lock contention + concurrent /health blocking check
        if include_lock_test:
            shared_thread = f"load-lock-{uuid.uuid4().hex[:8]}"
            lock_task = _run_burst(
                client,
                scenario="triage-lock-contention",
                method="POST",
                path="/v1/triage",
                total_requests=10,
                concurrency=10,
                json_body={"message": "Investigate TXN-901", "thread_id": shared_thread},
            )
            # Fire /health concurrently while the LLM runs to prove event loop stays non-blocking
            bg_health_task = _run_burst(
                client,
                scenario="health-during-llm",
                method="GET",
                path="/health",
                total_requests=50,
                concurrency=10,
            )
            lock_summary, bg_health = await asyncio.gather(lock_task, bg_health_task)
            _print_summary(lock_summary)
            _print_summary(bg_health)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run concurrency load tests against Triage API.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--skip-lock-test", action="store_true")
    args = parser.parse_args()
    asyncio.run(run_suite(args.base_url, include_lock_test=not args.skip_lock_test))


if __name__ == "__main__":
    main()
