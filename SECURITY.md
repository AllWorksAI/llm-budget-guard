# Security Policy

## Supported versions

`llm-budget-guard` is pre-1.0. Security fixes land on `main` and in the latest
released version.

## Reporting a vulnerability

Please use GitHub's private vulnerability reporting on this repository
("Security" tab -> "Report a vulnerability") instead of opening a public issue.
Do not include API keys, account identifiers or other secrets in a report.

You can expect an initial response within a few days. This is a small,
single-maintainer project without a paid support contract, so please plan for a
best-effort timeline.

## Scope

This library never transmits data anywhere: it makes no network calls, holds no
credentials and only reads/writes the local SQLite ledger you point it at. The
most relevant classes of issue are therefore:

- budget enforcement bypass (a path that spends without reserving first),
- local file handling (ledger paths, config parsing, symlink/`..` tricks),
- denial of service through malformed configuration or pathological inputs.

Vulnerabilities in the LLM providers or in client libraries you pair with this
guard are out of scope and should be reported to those projects.

## Security model, in one paragraph

`llm-budget-guard` is an in-process accounting guard, not a security boundary.
It defends against accidental overspend and against concurrent in-flight calls
overshooting a budget. It cannot stop a determined process that edits the SQLite
ledger or skips the guard entirely; treat the ledger as an auditable record and
your provider-side hard limits as the final backstop.
