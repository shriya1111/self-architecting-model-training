"""Compare the ledger with Modal's own bill.

`modal billing report` gives cost per app, per hour and per resource (GPU type, CPU,
Memory, network egress). The ledger bills every job from its measured run time. This
module lines the two up, and estimates what an interrupted architect call really cost:
after calibration only the architect uses L40S time, so the L40S charge in the hours
around that call, minus the run time of the other architect calls in those hours, is
that call's GPU time.
"""
from __future__ import annotations

import json
import subprocess
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Optional

APP_NAME = "evolving-neural-architecture"


def fetch_billing(start: str, modal_bin: Optional[str] = None) -> list[dict]:
    """Hourly, per-resource cost rows for the workspace (requires a working Modal login).

    Modal returns timezone-naive timestamps in UTC; they are made explicit here."""
    import os
    import shutil
    import sys
    modal_bin = modal_bin or shutil.which("modal") or os.path.join(os.path.dirname(sys.executable), "modal")
    out = subprocess.run([modal_bin, "billing", "report", "--start", start, "--resolution", "h",
                          "--show-resources", "--json"], capture_output=True, text=True, check=True)
    rows = json.loads(out.stdout)
    for r in rows:
        ts = r.get("interval_start", "")
        if ts and not ts.endswith("Z") and "+" not in ts[10:] and "-" not in ts[10:]:
            r["interval_start"] = ts + "+00:00"
    return rows


def summarize(rows: list[dict], app: str = APP_NAME) -> dict:
    by_resource, by_hour = defaultdict(float), defaultdict(lambda: defaultdict(float))
    for r in rows:
        if r.get("description") != app:
            continue
        cost = float(r["cost"])
        by_resource[r["resource"]] += cost
        by_hour[r["interval_start"]][r["resource"]] += cost
    return {"total": round(sum(by_resource.values()), 4),
            "by_resource": {k: round(v, 4) for k, v in sorted(by_resource.items())},
            "by_hour": {h: {k: round(v, 4) for k, v in d.items()} for h, d in sorted(by_hour.items())}}


def _hour(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, tz=timezone.utc).replace(minute=0, second=0, microsecond=0)


def estimate_architect_call(rows: list[dict], call_start: float, other_calls: list[dict],
                            l40s_per_hour: float, full_rate_per_hour: float,
                            app: str = APP_NAME) -> Optional[dict]:
    """GPU seconds and cost of one architect call that left no timing record.

    other_calls: [{"started": ts, "seconds": run seconds}] for every other architect call
    whose time overlaps the hours examined. Returns None if those hours are not yet
    complete in the bill (the last hour must have ended)."""
    first = _hour(call_start)
    last_ts = max([call_start] + [c["started"] + c["seconds"] for c in other_calls])
    last = _hour(last_ts)
    if datetime.now(timezone.utc) < last + timedelta(hours=1, minutes=10):
        return None  # the bill for the last hour is not final yet
    l40s = 0.0
    for r in rows:
        if r.get("description") != app or r["resource"] != "L40S":
            continue
        t = datetime.fromisoformat(r["interval_start"]).astimezone(timezone.utc)
        if first <= t <= last:
            l40s += float(r["cost"])
    total_s = l40s / l40s_per_hour * 3600
    others_s = sum(c["seconds"] for c in other_calls)
    own_s = max(0.0, total_s - others_s)
    return {"l40s_cost_in_window": round(l40s, 4), "window_gpu_seconds": round(total_s, 1),
            "other_calls_seconds": round(others_s, 1), "call_gpu_seconds": round(own_s, 1),
            "call_cost_full_rate": round(own_s / 3600 * full_rate_per_hour, 4),
            "window": [first.isoformat(), last.isoformat()]}
