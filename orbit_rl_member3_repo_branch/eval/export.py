"""Structured exports: raw CSV, aggregate tables (CSV + Markdown), JSON metrics, configs, summary."""
from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np

from .runner import AgentResult


def _clean(o: Any):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def save_json(obj: Any, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(_clean(obj), f, indent=2)


def save_raw_csv(res: Mapping[str, AgentResult], path: str) -> int:
    rows = [r.row() for a in res.values() if a.available for r in a.records]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not rows:
        open(path, "w").close(); return 0
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k.startswith("comp_"), list(rows[0]).index(k) if k in rows[0] else 99, k))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    return len(rows)


def summary_rows(res: Mapping[str, AgentResult]) -> List[Dict[str, Any]]:
    rows = []
    for n, r in res.items():
        if not r.available:
            rows.append({"agent": n, "status": f"unavailable: {r.reason}"}); continue
        m = r.metrics
        f = lambda ci: f"[{ci[0]:.3g}, {ci[1]:.3g}]"
        md = m["miss_distance"]
        rows.append(_clean({"agent": n, "status": "ok", "episodes": m["n_episodes"],
                     "survival_rate_%": round(100 * m["survival_rate"]["value"], 2),
                     "survival_ci95_%": f"[{100*m['survival_rate']['ci95'][0]:.1f}, {100*m['survival_rate']['ci95'][1]:.1f}]",
                     "collisions_per_1000_threats": round(m["collisions_per_1000_threats"]["value"], 2),
                     "coll_ci95": f(m["collisions_per_1000_threats"]["ci95"]),
                     "threats": m["collisions_per_1000_threats"]["threats"],
                     "total_dv_m/s": round(m["total_dv"]["total"], 2),
                     "dv_per_ep_mean": round(m["total_dv"]["per_episode"]["mean"], 3),
                     "dv_per_ep_std": round(m["total_dv"]["per_episode"]["std"], 3),
                     "miss_median_m": round(md["median"], 1) if md["n"] else None,
                     "miss_p5_m": round(md["p5"], 1) if md["n"] else None,
                     "miss_p95_m": round(md["p95"], 1) if md["n"] else None,
                     "unnecessary_rate_%": None if not np.isfinite(m["unnecessary_maneuver_rate"]["value"]) else round(100 * m["unnecessary_maneuver_rate"]["value"], 2),
                     "maneuvers": m["unnecessary_maneuver_rate"]["maneuvers"],
                     "pulses_total": m["pulses"]["total"], "pulses_per_ep": round(m["pulses"]["per_episode"]["mean"], 2)}))
    return rows


def save_table(rows: List[Dict[str, Any]], csv_path: str, md_path: str) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    with open(md_path, "w") as f:
        f.write("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys) + "\n")
        for r in rows:
            f.write("| " + " | ".join("n/a" if r.get(k) is None else str(r.get(k, "")) for k in keys) + " |\n")


def save_all(res: Mapping[str, AgentResult], outdir: str, config: Mapping[str, Any]) -> Dict[str, str]:
    os.makedirs(outdir, exist_ok=True)
    paths = {"raw_csv": os.path.join(outdir, "raw_episodes.csv"), "table_csv": os.path.join(outdir, "comparison_table.csv"),
             "table_md": os.path.join(outdir, "comparison_table.md"), "metrics_json": os.path.join(outdir, "metrics.json"),
             "config_json": os.path.join(outdir, "experiment_config.json")}
    save_raw_csv(res, paths["raw_csv"])
    save_table(summary_rows(res), paths["table_csv"], paths["table_md"])
    save_json({n: ({"available": True, "metrics": r.metrics} if r.available else {"available": False, "reason": r.reason})
               for n, r in res.items()}, paths["metrics_json"])
    save_json(config, paths["config_json"])
    return paths
