"""Reproducible CLI for chronicle-impact benchmarks, Arrow export, and web fixtures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from chronicle_impact import __version__
from chronicle_impact.arrow_schema import SCHEMA_NAME, write_twin_path_ipc
from chronicle_impact.icaif26 import (
    compare_baseline_models,
    evaluate_icaif26_ladder,
    simulate_twin_path_table,
)
from chronicle_impact.models.baselines import QR_HAWKES_SSM, SHORT_CONTEXT_SSM, STATIC_REPLAY
from chronicle_impact.proofmark_compat import discover_local_proofmark_certs
from chronicle_impact.shortfall_arena import compute_regret_matrix
from chronicle_impact.toxicity_hazard import compute_toxicity_survival_report


def _native_status() -> dict[str, Any]:
    try:
        from chronicle_impact import _native  # type: ignore[attr-defined]

        return {"available": True, "version": getattr(_native, "__version__", __version__)}
    except ImportError as exc:
        return {"available": False, "reason": str(exc)}


def _build_full_report(*, eval_days: int, seed: int) -> dict[str, Any]:
    ladder = compare_baseline_models(seed=seed, eval_days=eval_days)
    regret = compute_regret_matrix(eval_days=eval_days, seed=seed)
    toxicity = compute_toxicity_survival_report(seed=seed)
    twin_table = simulate_twin_path_table(n_steps=96, seed=seed)
    # Compact sample of 3-arm trajectories for web visualization.
    import pyarrow as pa

    # Cast Timestamp(ns) to int64 so nanosecond deltas stay exact without datetime truncation.
    ts_col = twin_table.column("ts_event_ns").cast(pa.int64()).to_pylist()
    arm_col = twin_table.column("arm_id").to_pylist()
    mid_col = twin_table.column("mid_px_1e9").to_pylist()
    eff_col = twin_table.column("efficient_px_1e9").to_pylist()
    bid_col = twin_table.column("bid_depth_l1_l10").to_pylist()
    ask_col = twin_table.column("ask_depth_l1_l10").to_pylist()
    fill_col = twin_table.column("child_fill_qty").to_pylist()

    t0 = int(ts_col[0])
    twin_steps: list[dict[str, Any]] = []
    for i in range(0, len(arm_col), 3):
        t_val = int(ts_col[i])
        arms_dict: dict[str, Any] = {}
        for j in range(3):
            aid = int(arm_col[i + j])
            name = {0: "free", 1: "visible", 2: "blind"}[aid]
            arms_dict[name] = {
                "mid_px": mid_col[i + j] / 1e9,
                "efficient_px": eff_col[i + j] / 1e9,
                "bid_l1": int(bid_col[i + j][0]),
                "ask_l1": int(ask_col[i + j][0]),
                "bid_depth_total": int(sum(bid_col[i + j])),
                "ask_depth_total": int(sum(ask_col[i + j])),
                "child_fill_qty": int(fill_col[i + j]),
            }
        twin_steps.append(
            {
                "step": i // 3,
                "t_ms": (t_val - t0) / 1e6,
                "arms": arms_dict,
            }
        )

    return {
        "schema_version": "chronicle.report.v1",
        "package_version": __version__,
        "arrow_schema": SCHEMA_NAME,
        "seed": seed,
        "eval_days": eval_days,
        "hardware_note": (
            "Measured on local synthetic ground-truth fixtures (CPU / Apple Silicon). "
            "H100/A10 throughput and real Databento MBO numbers: pending Databricks validation."
        ),
        "native_extension": _native_status(),
        "icaif26_comparison": ladder,
        "regret_matrix": regret,
        "toxicity_survival": toxicity,
        "twin_path_sample": twin_steps,
    }


def _cmd_info(args: argparse.Namespace) -> int:
    certs = {k: str(v) for k, v in discover_local_proofmark_certs().items()}
    payload = {
        "package": "chronicle-impact",
        "version": __version__,
        "arrow_schema": SCHEMA_NAME,
        "native_extension": _native_status(),
        "discovered_proofmark_certs": certs,
        "gpu_validation": "pending Databricks validation",
    }
    if args.strict_certs and len(certs) < 2:
        print(json.dumps(payload, indent=2), file=sys.stderr)
        print("strict-certs: sibling proofmark certificates not found", file=sys.stderr)
        return 1
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    model_map = {
        "static_replay": STATIC_REPLAY,
        "short_context_ssm": SHORT_CONTEXT_SSM,
        "qr_hawkes_ssm": QR_HAWKES_SSM,
    }
    if args.model == "all":
        payload: Any = compare_baseline_models(seed=args.seed, eval_days=args.days)
    else:
        payload = evaluate_icaif26_ladder(
            model_map[args.model], eval_days=args.days, seed=args.seed
        )
    text = json.dumps(payload, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


def _cmd_regret(args: argparse.Namespace) -> int:
    payload = compute_regret_matrix(eval_days=args.days, seed=args.seed)
    text = json.dumps(payload, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


def _cmd_toxicity(args: argparse.Namespace) -> int:
    payload = compute_toxicity_survival_report(seed=args.seed)
    text = json.dumps(payload, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


def _cmd_export_arrow(args: argparse.Namespace) -> int:
    table = simulate_twin_path_table(n_steps=args.steps, seed=args.seed)
    write_twin_path_ipc(table, args.out)
    print(f"wrote {table.num_rows} rows ({SCHEMA_NAME}) to {args.out}")
    return 0


def _cmd_export_web(args: argparse.Namespace) -> int:
    report = _build_full_report(eval_days=args.days, seed=args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote web fixture JSON to {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="chronicle-impact",
        description="Counterfactual L3 LOB Market-Impact World Model & Policy Regret Arena",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Print package, native extension, and cert status")
    p_info.add_argument("--strict-certs", action="store_true")
    p_info.set_defaults(func=_cmd_info)

    p_bench = sub.add_parser("benchmark", help="Run ICAIF '26 C1..C5 claim ladder")
    p_bench.add_argument(
        "--model",
        choices=("all", "static_replay", "short_context_ssm", "qr_hawkes_ssm"),
        default="all",
    )
    p_bench.add_argument("--days", type=int, default=25)
    p_bench.add_argument("--seed", type=int, default=20261222)
    p_bench.add_argument("--data-dir", type=str, default=None)
    p_bench.add_argument("--device", type=str, default="cpu")
    p_bench.add_argument("--out", type=str, default=None)
    p_bench.set_defaults(func=_cmd_benchmark)

    p_reg = sub.add_parser("regret-matrix", help="Run Sim-to-Truth Policy Regret Matrix")
    p_reg.add_argument("--days", type=int, default=25)
    p_reg.add_argument("--seed", type=int, default=20261222)
    p_reg.add_argument("--out", type=str, default=None)
    p_reg.set_defaults(func=_cmd_regret)

    p_tox = sub.add_parser("toxicity", help="Run latency-conditioned competing-risks survival")
    p_tox.add_argument("--seed", type=int, default=20261222)
    p_tox.add_argument("--out", type=str, default=None)
    p_tox.set_defaults(func=_cmd_toxicity)

    p_arrow = sub.add_parser("export-arrow", help="Export chronicle.twin_path.v1 Arrow IPC stream")
    p_arrow.add_argument("--steps", type=int, default=120)
    p_arrow.add_argument("--days", type=int, default=20)
    p_arrow.add_argument("--seed", type=int, default=20261222)
    p_arrow.add_argument("--out", type=str, required=True)
    p_arrow.set_defaults(func=_cmd_export_arrow)

    p_web = sub.add_parser("export-web-data", help="Export synthetic JSON fixture for web UI")
    p_web.add_argument("--days", type=int, default=25)
    p_web.add_argument("--seed", type=int, default=20261222)
    p_web.add_argument("--out", type=str, default="web/public/data/report.json")
    p_web.set_defaults(func=_cmd_export_web)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
