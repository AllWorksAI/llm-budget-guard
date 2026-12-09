"""Allow ``python -m llm_budget_guard`` to run the CLI."""

from __future__ import annotations

from llm_budget_guard.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
