"""Command-line interface for RecomputeGuard."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .config import CheckpointConfig
from .engine import evaluate_case
from .html import render_html_report
from .localize import localize_graph
from .repair import search_repairs
from .scenarios import SCENARIO_NAMES, builtin_case, default_config


def _config_from_args(args: argparse.Namespace, scenario: str) -> CheckpointConfig:
    base = default_config(scenario)
    preserve = base.preserve_rng_state if args.preserve_rng_state is None else args.preserve_rng_state
    return CheckpointConfig(
        use_reentrant=bool(args.use_reentrant),
        preserve_rng_state=bool(preserve),
        compile_backend=args.compile_backend,
        region_mask=base.region_mask,
    )


def _emit(payload: dict[str, Any], output: str | None) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if output:
        Path(output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


def _cmd_check(args: argparse.Namespace) -> int:
    case = builtin_case(args.scenario, seed=args.seed)
    config = _config_from_args(args, args.scenario)
    report = evaluate_case(case, config, seed=args.seed)
    payload = report.to_dict()
    _emit(payload, args.json)
    if args.json:
        print("safe" if report.safe else f"unsafe: {', '.join(report.violation_channels)}")
    return 0 if report.safe else 1


def _cmd_scan(args: argparse.Namespace) -> int:
    case = builtin_case(args.scenario, seed=args.seed)
    config = _config_from_args(args, args.scenario)
    report = search_repairs(case, config, seed=args.seed)
    payload = report.to_dict()
    _emit(payload, args.json)
    if args.json:
        if report.verified:
            print(f"verified repair: {report.recommended_strategy}")
        else:
            print("no verified repair found")
    return 0 if report.verified else 1


def _cmd_localize(args: argparse.Namespace) -> int:
    case = builtin_case(args.scenario, seed=args.seed)
    config = _config_from_args(args, args.scenario)
    report = localize_graph(case, config, seeds=(args.seed, args.seed + 1))
    payload = report.to_dict()
    _emit(payload, args.json)
    if args.json:
        if report.top1_region is None:
            print("no failing checkpoint region detected")
        else:
            print(f"localized region: {report.top1_region}")
    return 0 if report.top1_region is not None else 1


def _cmd_html(args: argparse.Namespace) -> int:
    reports_dir = Path(args.reports_dir)
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_html_report(reports_dir), encoding="utf-8")
    print(f"wrote {output}")
    return 0


def _cmd_version(_args: argparse.Namespace) -> int:
    from . import __version__

    print(__version__)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="recomputeguard",
        description="Numerical parity, localization and verified repair for PyTorch activation checkpointing.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--scenario", choices=SCENARIO_NAMES, required=True)
        sub.add_argument("--seed", type=int, default=0)
        sub.add_argument("--use-reentrant", action="store_true", default=False)
        sub.add_argument(
            "--preserve-rng-state",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Override the scenario default RNG preservation option.",
        )
        sub.add_argument("--compile-backend", choices=["eager", "aot_eager"], default=None)
        sub.add_argument("--json", default=None, help="Write JSON report to this path.")

    check = subparsers.add_parser("check", help="Compare ordinary and checkpointed execution.")
    add_common(check)
    check.set_defaults(func=_cmd_check)

    scan = subparsers.add_parser("scan", help="Search and verify safe alternatives.")
    add_common(scan)
    scan.set_defaults(func=_cmd_scan)

    localize = subparsers.add_parser("localize", help="Localize a failing checkpoint region.")
    add_common(localize)
    localize.set_defaults(func=_cmd_localize)

    html = subparsers.add_parser("html", help="Render offline HTML report from JSON evidence.")
    html.add_argument("--reports-dir", default="reports")
    html.add_argument("--out", default="reports/report.html")
    html.set_defaults(func=_cmd_html)

    version = subparsers.add_parser("version", help="Print package version.")
    version.set_defaults(func=_cmd_version)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
