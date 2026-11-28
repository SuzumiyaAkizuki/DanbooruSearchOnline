"""Shared latency bucket definitions and percentile calculation."""

import math


LIMITS_MS = (100, 250, 500, 1_000, 2_000, 5_000, 10_000, 30_000, 60_000, 120_000)
OVERFLOW_KEY = f"gt_{LIMITS_MS[-1]}"
BUCKET_LABELS = {
    f"le_{upper}": f"{lower / 1000:g}–{upper / 1000:g} s"
    for lower, upper in zip((0, *LIMITS_MS[:-1]), LIMITS_MS)
}
BUCKET_LABELS[OVERFLOW_KEY] = f"> {LIMITS_MS[-1] / 1000:g} s"


def latency_bucket(duration_ms: float) -> str:
    for upper in LIMITS_MS:
        if duration_ms <= upper:
            return f"le_{upper}"
    return OVERFLOW_KEY


def summarize_latency(raw: dict) -> dict:
    count = int(raw.get("count", 0))
    buckets = raw.get("buckets", {})
    complete = count > 0 and sum(buckets.get(key, 0) for key in BUCKET_LABELS) == count
    p95, overflow = None, False
    if complete:
        target = math.ceil(count * .95)
        cumulative = 0
        for upper in LIMITS_MS:
            cumulative += buckets.get(f"le_{upper}", 0)
            if cumulative >= target:
                p95 = upper
                break
        else:
            p95, overflow = LIMITS_MS[-1], True
    return {
        "count": count,
        "average_ms": round(raw.get("sum_ms", 0) / count, 1) if count else None,
        "p95_ms": p95,
        "p95_overflow": overflow,
        "distribution_available": complete,
    }
