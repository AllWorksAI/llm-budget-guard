# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-10

### Added

- `BudgetGuard` with pre-call estimation, atomic reservation and post-call
  settlement from provider-reported token usage.
- Daily and monthly budgets in a configurable IANA timezone, enforced against
  settled spend plus live reservations.
- SQLite ledger (`Ledger`) with WAL, `BEGIN IMMEDIATE` reservations, reservation
  TTL for leaked reservations from crashed processes, and per-window reporting.
- Price catalogue with `provider/model` keys, wildcard and override precedence,
  `as_of` and `source` per entry, plus an illustrative sample catalogue.
- Usage extractors for OpenAI chat and Responses payloads, Anthropic Messages and
  Gemini `usageMetadata`, with an `auto` detector and an explicit constructor.
- Fallback chains per task via `BudgetGuard.call`, recording every attempt and
  raising `AllCandidatesFailed` when no candidate succeeds.
- `lbg` CLI: `init`, `status`, `usage`, `check`, `prices`, `demo`.
- Offline `lbg demo` with a mock provider, simulated failures and concurrency.
- Integer micro-unit money helpers, so no budget is ever computed in floats.
