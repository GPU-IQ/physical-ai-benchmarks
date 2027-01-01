"""CPU-only study design utilities. Values supplied by caller, no inferred deadlines."""

from math import isfinite


def ledger(plan, events, end, deadline):
    """Times in integer host-monotonic ns. plan maps unique ID to arrival.
    events: (id, kind, timestamp). An unsubmitted ID is unknown unless explicit.
    Keep the event log even after timeout. Never count late replies as successes.
    """
    if deadline <= 0 or any(t >= end for t in plan.values()):
        raise ValueError("window")
    states = {k: {} for k in plan}
    for k, kind, t in events:
        if k not in states or t < plan[k]:
            raise ValueError("unknown or early")
        a = states[k]
        if kind in a or (a and t < max(a.values())):
            raise ValueError("duplicate or reversed")
        if kind in ("submitted", "cutoff", "rejected", "superseded", "dropped", "expired"):
            if a:
                raise ValueError("conflicting admission")
        elif kind in ("timeout", "received", "invalid"):
            if "submitted" not in a or "received" in a or "invalid" in a:
                raise ValueError("bad completion")
        else:
            raise ValueError(kind)
        a[kind] = t
    for k, a in states.items():
        t = plan[k]
        if "received" in a:
            result = "late" if "timeout" in a or a["received"] > t + deadline else "on_time"
        elif "submitted" in a:
            result = "invalid" if "invalid" in a else "timeout" if "timeout" in a else "unfinished"
        else:
            result = next(iter(a), "unknown")
        yield dict(id=k, scheduled=t, **a, outcome=result)


def energy(samples, max_gap, successes):
    """Integrate whole-robot battery-terminal W over s. Require complete metering."""
    if len(samples) < 2 or max_gap <= 0 or successes < 0:
        raise ValueError("coverage")
    if any(not isfinite(t) or not isfinite(p) for t, p in samples):
        raise ValueError("meter")
    wh = 0
    for (t, p), (u, q) in zip(samples, samples[1:]):
        if not 0 < u - t <= max_gap:
            raise ValueError("meter gap")
        wh += (p + q) * (u - t) / 7200
    return wh, wh / successes if successes else None


def economics(local_cost, local_tasks, hybrid_cost, hybrid_tasks, provider_cost, robots, months):
    """Undiscounted screening only. Same horizon. Provider cost is fleet-wide.
    Hybrid cost per robot excludes service fee. Provider floor excludes profit.
    """
    if (
        min(local_tasks, hybrid_tasks, robots, months) <= 0
        or min(local_cost, hybrid_cost, provider_cost) < 0
    ):
        raise ValueError("infeasible")
    ceiling = (local_cost * hybrid_tasks / local_tasks - hybrid_cost) / months
    floor = provider_cost / robots / months
    return ceiling, floor, ceiling - floor
