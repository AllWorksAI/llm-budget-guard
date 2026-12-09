"""Command line interface (``lbg``).

Exit codes: ``0`` success, ``1`` budget denial (``lbg check``), ``2`` usage or
configuration error.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from llm_budget_guard import __version__
from llm_budget_guard.config import DEFAULT_CONFIG_NAME, GuardConfig, example_toml
from llm_budget_guard.demo import explain, run_demo
from llm_budget_guard.errors import ConfigurationError, LBGError
from llm_budget_guard.guard import BudgetGuard
from llm_budget_guard.ledger import UsageRow
from llm_budget_guard.money import format_money, to_micros
from llm_budget_guard.windows import last_days_bounds, parse_instant, resolve_timezone

EXIT_OK = 0
EXIT_DENIED = 1
EXIT_ERROR = 2


# -- output helpers -------------------------------------------------------


def _print_json(data: dict[str, Any]) -> None:
    """Print one JSON object."""
    print(json.dumps(data, indent=2))


def _print_pairs(pairs: Sequence[tuple[str, str]]) -> None:
    """Print aligned ``label  value`` lines."""
    width = max(len(label) for label, _ in pairs)
    for label, value in pairs:
        print(f"{label:<{width}}  {value}")


def _print_table(headers: Sequence[str], rows: Sequence[Sequence[str]], left: int = 1) -> None:
    """Print a table whose first ``left`` columns are left-aligned."""
    widths = [max(map(len, column)) for column in zip(headers, *rows, strict=True)]
    for row in (headers, *rows):
        cells = [
            f"{cell:<{width}}" if index < left else f"{cell:>{width}}"
            for index, (cell, width) in enumerate(zip(row, widths, strict=True))
        ]
        print("  ".join(cells).rstrip())


def _money(micros: int | None, currency: str) -> str:
    """Format an amount that may be unlimited."""
    return "unlimited" if micros is None else format_money(micros, currency)


def _timestamp(ts_us: int, timezone: str) -> str:
    """Format an epoch timestamp as local ISO 8601 with second precision."""
    zone = resolve_timezone(timezone)
    moment = datetime.fromtimestamp(0, tz=resolve_timezone("UTC")) + timedelta(microseconds=ts_us)
    return moment.astimezone(zone).isoformat(timespec="seconds")


# -- commands -------------------------------------------------------------


def _cmd_init(args: argparse.Namespace) -> int:
    """Write the example configuration."""
    path = Path(args.path or args.config or DEFAULT_CONFIG_NAME)
    try:
        with path.open("w" if args.force else "x", encoding="utf-8") as stream:
            stream.write(example_toml())
    except FileExistsError:
        raise ConfigurationError(f"{path} already exists; use --force to overwrite it") from None
    except OSError as exc:
        raise ConfigurationError(f"cannot write {path}: {exc.strerror}") from None
    if args.json:
        _print_json({"path": str(path), "written": True})
    else:
        print(f"Wrote {path}. Review the budgets and prices before relying on them.")
    return EXIT_OK


def _cmd_status(args: argparse.Namespace) -> int:
    """Show both budget windows."""
    config = GuardConfig.load(args.config)
    with BudgetGuard(config) as guard:
        snapshot = guard.remaining()
    windows = {
        "daily": (
            snapshot.daily_limit_micros,
            snapshot.spent_micros,
            snapshot.reserved_micros,
            snapshot.day_remaining_micros,
            snapshot.day_window,
        ),
        "monthly": (
            snapshot.monthly_limit_micros,
            snapshot.month_spent_micros,
            snapshot.month_reserved_micros,
            snapshot.month_remaining_micros,
            snapshot.month_window,
        ),
    }
    used = {
        name: round(100 * (spent + reserved) / limit, 1) if limit else None
        for name, (limit, spent, reserved, _, _) in windows.items()
    }
    if args.json:
        report: dict[str, Any] = {
            "currency": config.currency,
            "timezone": config.timezone,
            "ledger": str(config.db_path),
        }
        for name, (limit, spent, reserved, remaining, window) in windows.items():
            report[name] = {
                "limit_micros": limit,
                "spent_micros": spent,
                "reserved_micros": reserved,
                "remaining_micros": remaining,
                "used_percent": used[name],
                "resets_at": _timestamp(window[1], config.timezone),
            }
        _print_json(report)
        return EXIT_OK
    _print_pairs(
        [
            ("Currency", config.currency),
            ("Timezone", config.timezone),
            ("Ledger", str(config.db_path)),
        ]
    )
    print()
    _print_table(
        ("Window", "Limit", "Spent", "Reserved", "Remaining", "Used", "Resets at"),
        [
            (
                name,
                _money(limit, config.currency),
                _money(spent, config.currency),
                _money(reserved, config.currency),
                _money(remaining, config.currency),
                "-" if used[name] is None else f"{used[name]}%",
                _timestamp(window[1], config.timezone),
            )
            for name, (limit, spent, reserved, remaining, window) in windows.items()
        ],
    )
    return EXIT_OK


def _usage_table(title: str, rows: Sequence[UsageRow], currency: str) -> None:
    """Print one aggregate table."""
    _print_table(
        (title, "Calls", "Failed", "Input", "Output", "Cached", "Cost", "Share"),
        [
            (
                row.key or "(no task)",
                str(row.calls),
                str(row.failed_calls),
                str(row.input_tokens),
                str(row.output_tokens),
                str(row.cached_input_tokens),
                format_money(row.cost_micros, currency),
                f"{row.share:.1%}",
            )
            for row in rows
        ],
    )


def _cmd_usage(args: argparse.Namespace) -> int:
    """Show aggregates and recent calls."""
    config = GuardConfig.load(args.config)
    since_us: int | None = None
    until_us: int | None = None
    if args.days is not None:
        if args.since is not None or args.until is not None:
            raise ConfigurationError("--days cannot be combined with --since or --until")
        now_us = time.time_ns() // 1000
        since_us, until_us = last_days_bounds(now_us, args.days, config.timezone)
    if args.since is not None:
        since_us = parse_instant(args.since, config.timezone)
    if args.until is not None:
        until_us = parse_instant(args.until, config.timezone)
    with BudgetGuard(config) as guard:
        report = guard.usage(since_us=since_us, until_us=until_us, task=args.task)
        records = guard.records(
            since_us=since_us, until_us=until_us, task=args.task, limit=args.limit
        )
    if args.json:
        _print_json(
            {
                "currency": config.currency,
                "since_us": since_us,
                "until_us": until_us,
                "total": asdict(report.total),
                "by_model": [asdict(row) for row in report.by_model],
                "by_task": [asdict(row) for row in report.by_task],
                "recent": [asdict(record) for record in records],
            }
        )
        return EXIT_OK
    if not records:
        print("No calls recorded in this period.")
        return EXIT_OK
    _usage_table("Model", (*report.by_model, _total(report.total)), config.currency)
    print()
    _usage_table("Task", report.by_task, config.currency)
    if report.total.unreconciled_calls:
        print(
            f"\n{report.total.unreconciled_calls} call(s) reported no usage and were booked"
            " at their estimate."
        )
    print()
    _print_table(
        ("Recent calls", "Model", "Task", "Status", "Tokens", "Estimate", "Cost"),
        [
            (
                _timestamp(record.started_us, config.timezone),
                f"{record.provider}/{record.model}",
                record.task or "-",
                record.status,
                str(record.input_tokens + record.cached_input_tokens + record.output_tokens),
                format_money(record.estimated_micros, config.currency),
                format_money(record.cost_micros, config.currency),
            )
            for record in records
        ],
        left=4,
    )
    return EXIT_OK


def _total(row: UsageRow) -> UsageRow:
    """Label the grand total for display."""
    return UsageRow(**{**asdict(row), "key": "Total"})


def _cmd_check(args: argparse.Namespace) -> int:
    """Tell whether a call would be admitted."""
    config = GuardConfig.load(args.config)
    with BudgetGuard(config) as guard:
        result = guard.check(
            args.provider,
            args.model,
            input_tokens=args.input_tokens,
            max_output_tokens=args.max_output_tokens,
        )
    if args.json:
        _print_json(
            {
                "provider": args.provider,
                "model": args.model,
                "currency": config.currency,
                **asdict(result),
            }
        )
    else:
        _print_pairs(
            [
                ("Decision", "allowed" if result.allowed else "denied"),
                ("Model", f"{args.provider}/{args.model}"),
                ("Estimate", _money(result.estimated_micros, config.currency)),
                ("Left today", _money(result.day_remaining_micros, config.currency)),
                ("Left this month", _money(result.month_remaining_micros, config.currency)),
                ("Reason", result.reason),
            ]
        )
    return EXIT_OK if result.allowed else EXIT_DENIED


def _cmd_prices(args: argparse.Namespace) -> int:
    """Show the active catalogue."""
    config = GuardConfig.load(args.config)
    entries = [(key, price) for key, price in config.prices.items() if args.model in (None, key)]
    if args.model is not None and not entries:
        # Accept a bare model name, or resolve "provider/model" like a call would.
        provider, separator, model = args.model.partition("/")
        match = config.prices.find(provider, model) if separator else None
        entries = (
            [match]
            if match
            else [e for e in config.prices.items() if e[0].partition("/")[2] == args.model]
        )
        if not entries:
            raise ConfigurationError(f"no price configured for {args.model!r}")
    if args.json:
        _print_json(
            {
                "currency": config.currency,
                "unit": "per million tokens",
                "prices": {
                    key: {
                        "input_per_mtok": str(price.input_per_mtok),
                        "output_per_mtok": str(price.output_per_mtok),
                        "cached_input_per_mtok": None
                        if price.cached_input_per_mtok is None
                        else str(price.cached_input_per_mtok),
                        "as_of": price.as_of,
                        "source": price.source,
                    }
                    for key, price in entries
                },
            }
        )
        return EXIT_OK
    if not entries:
        print("No prices configured.")
        return EXIT_OK
    print(f"Prices in {config.currency} per million tokens\n")
    _print_table(
        ("Model", "As of", "Source", "Input", "Output", "Cached input"),
        [
            (
                key,
                price.as_of or "-",
                price.source or "-",
                str(price.input_per_mtok),
                str(price.output_per_mtok),
                "-" if price.cached_input_per_mtok is None else str(price.cached_input_per_mtok),
            )
            for key, price in entries
        ],
        left=3,
    )
    return EXIT_OK


def _cmd_demo(args: argparse.Namespace) -> int:
    """Run the offline demo."""
    report = run_demo(
        calls=args.calls, workers=args.workers, budget_micros=args.budget, seed=args.seed
    )
    if args.json:
        _print_json({**report, "summary": explain(report)})
        return EXIT_OK
    currency = report["currency"]
    print(f"llm-budget-guard {report['note']}\n")
    _print_table(
        ("Model", "Calls", "Failed", "Input", "Output", "Cost"),
        [
            (
                str(row["model"]),
                str(row["calls"]),
                str(row["failed_calls"]),
                str(row["input_tokens"]),
                str(row["output_tokens"]),
                format_money(row["cost_micros"], currency),
            )
            for row in report["models"]
        ],
    )
    print()
    _print_pairs(
        [
            ("Calls", f"{report['calls']} on {report['workers']} worker thread(s)"),
            ("Succeeded", str(report["succeeded"])),
            ("Blocked", str(report["blocked"])),
            (
                "Fallbacks",
                f"{report['fallbacks']} ({report['fallbacks_after_failure']} after a failure,"
                f" {report['fallbacks_after_denial']} after a budget denial)",
            ),
            ("Estimated cost", format_money(report["estimated_micros"], currency)),
            ("Actual cost", format_money(report["actual_micros"], currency)),
            ("Released", format_money(report["released_micros"], currency)),
            ("Daily budget", format_money(report["budget_micros"], currency)),
            ("Remaining", format_money(report["remaining_micros"], currency)),
        ]
    )
    print(f"\n{explain(report)}")
    return EXIT_OK


# -- argument parsing -----------------------------------------------------


def _bounded_int(minimum: int, maximum: int) -> Callable[[str], int]:
    """Return an argparse type accepting integers in a range."""

    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
        if not minimum <= value <= maximum:
            raise argparse.ArgumentTypeError(f"must be between {minimum} and {maximum}")
        return value

    return parse


def _amount(text: str) -> int:
    """Parse a monetary argument into micros."""
    try:
        return to_micros(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def build_parser() -> argparse.ArgumentParser:
    """Build the ``lbg`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="lbg", description="Local budget guard for LLM API calls."
    )
    parser.add_argument("--version", action="version", version=f"lbg {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        metavar="PATH",
        help=f"configuration file (default: $LBG_CONFIG, then ./{DEFAULT_CONFIG_NAME})",
    )
    common.add_argument("--json", action="store_true", help="print one JSON object")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add(name: str, handler: Callable[[argparse.Namespace], int], text: str) -> Any:
        command = commands.add_parser(name, parents=[common], help=text, description=text)
        command.set_defaults(handler=handler)
        return command

    init = add("init", _cmd_init, "Write a commented example configuration.")
    init.add_argument(
        "--path", help=f"file to write (default: --config, then {DEFAULT_CONFIG_NAME})"
    )
    init.add_argument("--force", action="store_true", help="overwrite an existing file")

    add("status", _cmd_status, "Show limits, spend and remaining budget.")

    usage = add("usage", _cmd_usage, "Show usage per model and task, and recent calls.")
    usage.add_argument(
        "--days", type=_bounded_int(1, 100_000), help="last N calendar days, today included"
    )
    usage.add_argument("--since", metavar="ISO", help="start date or time, inclusive")
    usage.add_argument("--until", metavar="ISO", help="end date or time, exclusive")
    usage.add_argument("--task", help="only calls with this task label")
    usage.add_argument(
        "--limit",
        type=_bounded_int(1, 1_000_000),
        default=10,
        help="number of recent calls to list (default: 10)",
    )

    check = add("check", _cmd_check, "Check whether a call fits the budget; exit 1 if not.")
    check.add_argument("--provider", required=True)
    check.add_argument("--model", required=True)
    check.add_argument("--input-tokens", required=True, type=int, metavar="N")
    check.add_argument("--max-output-tokens", type=int, metavar="N")

    prices = add("prices", _cmd_prices, "Show the active price catalogue.")
    prices.add_argument("--model", help="only this model ('provider/model' or bare model name)")

    demo = add(
        "demo",
        _cmd_demo,
        "Run an offline demo on a temporary ledger; your configuration is not used.",
    )
    demo.add_argument("--calls", type=_bounded_int(1, 10_000), default=20, metavar="N")
    demo.add_argument("--workers", type=_bounded_int(1, 64), default=4, metavar="N")
    demo.add_argument(
        "--budget", type=_amount, metavar="X", help="daily budget (default: scales with --calls)"
    )
    demo.add_argument("--seed", type=int, default=7, metavar="S")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return its exit code.

    Args:
        argv: Arguments without the program name, ``sys.argv[1:]`` by default.
    """
    args = build_parser().parse_args(argv)
    handler: Callable[[argparse.Namespace], int] = args.handler
    try:
        return handler(args)
    except LBGError as exc:
        print(f"lbg: error: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
