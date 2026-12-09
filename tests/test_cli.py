"""The ``lbg`` command, run as a subprocess."""

from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path
from typing import Any

import pytest

import llm_budget_guard
from helpers import run_cli
from llm_budget_guard import BudgetGuard, GuardConfig, Usage
from llm_budget_guard.cli import main

CONFIG = """
[guard]
db_path = "ledger.db"

[budgets]
daily = 0.001

[prices."acme/large"]
input_per_mtok = 1
output_per_mtok = 2
as_of = "2025-02-01"
source = "https://example.com/prices"

[prices."other/*"]
input_per_mtok = 5
output_per_mtok = 5
"""


@pytest.fixture
def config(tmp_path: Path) -> Path:
    path = tmp_path / "custom.toml"
    path.write_text(CONFIG, encoding="utf-8")
    return path


def spend(config: Path, tokens: int, task: str | None = None) -> None:
    with BudgetGuard.from_toml(config) as guard:
        held = guard.reserve("acme", "large", input_tokens=tokens, max_output_tokens=0, task=task)
        guard.settle(held, Usage(tokens, 0))


def run_json(*args: str, cwd: Path, code: int = 0) -> dict[str, Any]:
    result = run_cli(*args, "--json", cwd=cwd)
    assert result.returncode == code, result.stderr
    data = json.loads(result.stdout)
    assert isinstance(data, dict)
    return data


def test_version_matches_the_package_metadata(tmp_path: Path) -> None:
    result = run_cli("--version", cwd=tmp_path)
    assert (result.returncode, result.stdout.strip()) == (0, f"lbg {llm_budget_guard.__version__}")
    pyproject = Path(__file__).parents[1] / "pyproject.toml"
    declared = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    assert llm_budget_guard.__version__ == declared


def test_init_writes_a_loadable_config_and_never_overwrites(tmp_path: Path) -> None:
    result = run_cli("init", cwd=tmp_path)
    target = tmp_path / "lbg.toml"
    assert result.returncode == 0
    assert "lbg.toml" in result.stdout
    assert GuardConfig.load(target, env={}) == GuardConfig.example()
    assert target.read_text(encoding="utf-8").count("#") > 5, "the example is commented"

    target.write_text("# mine\n", encoding="utf-8")
    refused = run_cli("init", cwd=tmp_path)
    assert refused.returncode == 2
    assert "--force" in refused.stderr
    assert target.read_text(encoding="utf-8") == "# mine\n"

    assert run_json("init", "--force", cwd=tmp_path)["written"] is True
    assert target.read_text(encoding="utf-8") != "# mine\n"


def test_init_to_custom_or_impossible_path(tmp_path: Path) -> None:
    assert run_cli("init", "--path", "a.toml", cwd=tmp_path).returncode == 0
    assert (tmp_path / "a.toml").is_file()
    result = run_cli("init", "--path", "missing/a.toml", cwd=tmp_path)
    assert result.returncode == 2
    assert "cannot write" in result.stderr


def test_status(tmp_path: Path, config: Path) -> None:
    spend(config, 250)
    report = run_json("status", "--config", str(config), cwd=tmp_path)
    assert (report["currency"], report["timezone"]) == ("USD", "UTC")
    assert Path(report["ledger"]) == tmp_path / "ledger.db"
    daily = report["daily"]
    assert (daily["limit_micros"], daily["spent_micros"], daily["reserved_micros"]) == (
        1000,
        250,
        0,
    )
    assert (daily["remaining_micros"], daily["used_percent"]) == (750, 25.0)
    assert report["monthly"]["limit_micros"] is None
    assert report["monthly"]["spent_micros"] == 250

    text = run_cli("status", "--config", str(config), cwd=tmp_path)
    assert text.returncode == 0
    for expected in ("$0.001", "$0.00025", "$0.00075", "25.0%", "unlimited", "ledger.db"):
        assert expected in text.stdout


def test_usage(tmp_path: Path, config: Path) -> None:
    empty = run_cli("usage", "--config", str(config), cwd=tmp_path)
    assert (empty.returncode, empty.stdout) == (0, "No calls recorded in this period.\n")
    spend(config, 100, task="chat")
    spend(config, 300)

    report = run_json("usage", "--config", str(config), "--limit", "1", cwd=tmp_path)
    assert report["total"]["calls"] == 2
    assert [(row["key"], row["cost_micros"]) for row in report["by_model"]] == [("acme/large", 400)]
    assert {row["key"]: row["share"] for row in report["by_task"]} == {"chat": 0.25, None: 0.75}
    assert len(report["recent"]) == 1

    base = ("usage", "--config", str(config))
    assert run_json(*base, "--task", "chat", cwd=tmp_path)["total"]["cost_micros"] == 100
    assert run_json(*base, "--until", "2020-01-01", cwd=tmp_path)["total"]["calls"] == 0
    assert run_json(*base, "--since", "2020-01-01", cwd=tmp_path)["total"]["calls"] == 2
    assert run_json(*base, "--days", "2", cwd=tmp_path)["total"]["calls"] == 2

    text = run_cli(*base, cwd=tmp_path).stdout
    for expected in ("acme/large", "Total", "(no task)", "chat", "75.0%", "$0.0004", "settled"):
        assert expected in text


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("--since", "yesterday"), "ISO 8601"),
        (("--days", "1", "--since", "2025-01-01"), "cannot be combined"),
        (("--days", "0"), "must be between"),
        (("--limit", "x"), "not an integer"),
    ],
)
def test_usage_rejects_bad_filters(
    tmp_path: Path, config: Path, arguments: tuple[str, ...], message: str
) -> None:
    result = run_cli("usage", "--config", str(config), *arguments, cwd=tmp_path)
    assert result.returncode == 2
    assert message in result.stderr


def test_check_exit_codes(tmp_path: Path, config: Path) -> None:
    base = ("check", "--config", str(config), "--provider", "acme", "--model", "large")
    zero_output = ("--max-output-tokens", "0")

    allowed = run_json(*base, "--input-tokens", "1000", *zero_output, cwd=tmp_path)
    assert (allowed["allowed"], allowed["estimated_micros"]) == (True, 1000)

    denied = run_json(*base, "--input-tokens", "1001", *zero_output, cwd=tmp_path, code=1)
    assert denied["allowed"] is False
    assert "daily budget exceeded" in denied["reason"]
    text = run_cli(*base, "--input-tokens", "1001", *zero_output, cwd=tmp_path)
    assert text.returncode == 1
    assert "denied" in text.stdout

    negative = run_cli(*base, "--input-tokens", "-1", cwd=tmp_path)
    assert negative.returncode == 2
    assert "must not be negative" in negative.stderr
    assert run_cli("check", "--provider", "acme", cwd=tmp_path).returncode == 2


def test_check_unknown_model_under_strict_pricing(tmp_path: Path, config: Path) -> None:
    result = run_cli(
        *("check", "--config", str(config), "--provider", "acme", "--model", "nope"),
        *("--input-tokens", "1"),
        cwd=tmp_path,
    )
    assert result.returncode == 2
    assert "no price configured for 'acme/nope'" in result.stderr
    assert "Traceback" not in result.stderr


def test_prices(tmp_path: Path, config: Path) -> None:
    report = run_json("prices", "--config", str(config), cwd=tmp_path)
    assert list(report["prices"]) == ["acme/large", "other/*"]
    assert report["prices"]["acme/large"] == {
        "input_per_mtok": "1",
        "output_per_mtok": "2",
        "cached_input_per_mtok": None,
        "as_of": "2025-02-01",
        "source": "https://example.com/prices",
    }
    for query, key in [
        ("acme/large", "acme/large"),
        ("large", "acme/large"),
        ("other/thing", "other/*"),
    ]:
        found = run_json("prices", "--config", str(config), "--model", query, cwd=tmp_path)
        assert list(found["prices"]) == [key]
    text = run_cli("prices", "--config", str(config), cwd=tmp_path).stdout
    assert "As of" in text
    assert "https://example.com/prices" in text
    missing = run_cli("prices", "--config", str(config), "--model", "nope", cwd=tmp_path)
    assert missing.returncode == 2
    assert not (tmp_path / "ledger.db").exists(), "listing prices needs no ledger"


def test_errors_are_one_line_without_traceback(tmp_path: Path) -> None:
    broken = tmp_path / "broken.toml"
    broken.write_text("[guard\n", encoding="utf-8")
    corrupt = tmp_path / "corrupt.db"
    corrupt.write_bytes(b"not a database, really" * 100)
    cases: list[tuple[list[str], dict[str, str]]] = [
        (["status", "--config", str(broken)], {}),
        (["status", "--config", str(tmp_path / "absent.toml")], {}),
        (["status"], {"LBG_DB_PATH": str(corrupt)}),
        (["status"], {"LBG_DB_PATH": str(tmp_path)}),
        (["status"], {"LBG_DAILY_BUDGET": "-5"}),
    ]
    for args, env in cases:
        result = run_cli(*args, cwd=tmp_path, **env)
        assert result.returncode == 2, args
        assert result.stdout == ""
        assert result.stderr.startswith("lbg: error: ")
        assert result.stderr.count("\n") == 1


def test_no_destructive_commands_exist(capsys: pytest.CaptureFixture[str]) -> None:
    for command in ("reset", "delete"):
        with pytest.raises(SystemExit) as caught:
            main([command])
        assert caught.value.code == 2
    with pytest.raises(SystemExit) as caught:
        main([])
    assert caught.value.code == 2
    capsys.readouterr()


def test_demo_json_is_deterministic_and_isolated(tmp_path: Path) -> None:
    ledger = tmp_path / "real.db"
    args = ("demo", "--calls", "20", "--workers", "4", "--json")
    first, second = (run_cli(*args, cwd=tmp_path, LBG_DB_PATH=str(ledger)) for _ in range(2))
    assert first.returncode == 0, first.stderr
    assert first.stdout == second.stdout
    report = json.loads(first.stdout)
    assert report["succeeded"] + report["blocked"] == 20
    assert not ledger.exists()
    assert not (Path(os.environ["HOME"]) / ".local").exists()


def test_demo_text_and_bad_arguments(tmp_path: Path) -> None:
    result = run_cli("demo", "--calls", "8", "--budget", "1", "--seed", "3", cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    for expected in ("illustrative demo rates", "Blocked", "Fallbacks", "Remaining", "$1.00"):
        assert expected in result.stdout
    for bad in (("--calls", "0"), ("--workers", "0"), ("--budget", "-1"), ("--budget", "x")):
        assert run_cli("demo", *bad, cwd=tmp_path).returncode == 2
