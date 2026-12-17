# llm-budget-guard

A small, dependency-free budget guard for LLM API calls. It estimates what a call will cost **before** you
make it, refuses the call when it would break a daily or monthly budget, and books the real cost afterwards
from the token usage your provider reports.

```python
from llm_budget_guard import BudgetGuard, auto_usage

guard = BudgetGuard.from_toml("lbg.toml")

with guard.charge("openai", "gpt-4o-mini", input_tokens=1200, max_output_tokens=400) as held:
    response = client.chat.completions.create(...)  # your existing client, unchanged
    record = guard.settle(held, auto_usage(response))  # real cost booked, reservation released
```

- **Runs next to your client, not instead of it.** No proxy, no gateway, no new SDK, no network calls.
- **Atomic reservations.** The check and the reservation happen in one SQLite `BEGIN IMMEDIATE`
  transaction, so concurrent threads and processes cannot collectively reserve more than the budget allows.
  Two cases still end up above the limit and are booked in full rather than hidden: a call that costs more
  than it reserved, and a call still running when its reservation expires (see
  [limitations](#supported-scope-and-known-limitations)).
- **Money is integers.** Costs are computed and stored in integer micro-units, never floats.
- **Durable.** Spend survives restarts in a local SQLite ledger you own.
- **Offline demo.** `lbg demo` exercises budgeting, concurrency and fallback against a mock provider — no
  API key, no spend.
- **Standard library only.** Python 3.11+, zero runtime dependencies.

## The problem

Applications built on LLM APIs increasingly run many concurrent calls — agent loops, evaluation sweeps,
background jobs — and the question "will this run cost more than I allowed?" is normally answered after the
fact, on a dashboard, once the invoice exists. Provider dashboards report what you already spent; they do
not refuse the next call.

This library is the guard rail in front of the call: a local ledger, a price catalogue you control, and a
reservation taken before the request leaves your process and reconciled against the provider's reported
usage when the response arrives.

## How it differs from a gateway

| | Gateway / proxy | `llm-budget-guard` |
|---|---|---|
| Where it runs | separate service you deploy and route through | a library import in your own process |
| Client changes | base-URL or SDK switch, routing config | one wrapper around the call you already make |
| Failure domain | a new hop that can go down | no new network path |
| Scope | keys, routing, caching, budgets, logs | budget accounting only |
| Concurrency safety | per-process counters unless backed by shared state | one SQLite transaction, shared across threads and processes |
| Dependencies | a service stack | Python standard library |

It is not a replacement for a gateway. If you already route through one, this is what you put in front of
an application that talks to providers directly — or in front of an agent process that has to bound *its
own* spend without trusting a central service.

**After the call:** this library guards spend before and during requests. If you also need offline
team/project attribution, reconciliation of OpenAI/Anthropic cost exports against your usage log, and a
CI spend gate, see its MIT-licensed companion CLI:
[`AllWorksAI/llm-budget-guard-pro`](https://github.com/AllWorksAI/llm-budget-guard-pro).

## Install

Requires Python 3.11 or newer. There are no runtime dependencies. (No PyPI release yet: install from the
repository.)

```bash
git clone https://github.com/AllWorksAI/llm-budget-guard.git
cd llm-budget-guard
python -m venv .venv && .venv/bin/pip install -e .
.venv/bin/lbg demo
```

## Quick start

Create a configuration:

```bash
lbg init                 # writes a commented lbg.toml
```

```toml
[guard]
db_path = "~/.local/state/llm-budget-guard/ledger.db"   # SQLite ledger
timezone = "UTC"                                        # where days and months begin
default_max_output_tokens = 1024                        # used when a call states no maximum
reservation_ttl_seconds = 300                           # releases budget held by a crashed process
strict_pricing = true                                   # an unpriced model is an error, not free

[budgets]
daily = 5.00
monthly = 100.00

[fallbacks]
chat = ["openai/gpt-4o-mini", "anthropic/claude-3-5-haiku-latest"]

[prices."openai/gpt-4o-mini"]
input_per_mtok = 0.15
output_per_mtok = 0.60
cached_input_per_mtok = 0.075
as_of = "2025-02-01"
source = "https://openai.com/api/pricing/"
```

(`lbg init` writes this file with a full sample catalogue. **Replace the rates with your provider's current
prices** — the shipped catalogue is illustrative, dated and sourced, and rates change.)

Then guard a call:

```python
from llm_budget_guard import BudgetExceeded, BudgetGuard, auto_usage

guard = BudgetGuard.from_toml("lbg.toml")

try:
    with guard.charge("openai", "gpt-4o-mini", input_tokens=1200, max_output_tokens=400) as held:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "Summarise this thread."}],
            max_tokens=400,
        )
        record = guard.settle(held, auto_usage(response))
except BudgetExceeded as exc:
    # Nothing was reserved and no request was made.
    raise
```

`input_tokens` is your estimate of the prompt (a tokenizer, a rough character count, or the previous turn's
count). `max_output_tokens` caps the worst case. If the request raises, settle it as failed so the
reservation is released:

```python
with guard.charge("openai", "gpt-4o-mini", input_tokens=1200, max_output_tokens=400) as held:
    try:
        response = client.chat.completions.create(...)
    except Exception as exc:
        guard.settle(held, None, status="failed", error=type(exc).__name__)
        raise
    record = guard.settle(held, auto_usage(response))
```

### One call, with fallback

`guard.call` wraps the whole sequence — estimate, reserve, call, extract usage, settle — and walks a
fallback chain when a provider fails or a candidate is out of budget:

```python
result = guard.call(
    task="chat",  # chain from [fallbacks] in lbg.toml
    request=lambda provider, model: client.chat.completions.create(model=model, messages=messages),
    estimate_input_tokens=1200,
    max_output_tokens=400,
)

print(result.provider, result.model, result.cost_micros)
for attempt in result.attempts:  # every candidate, and why it moved on
    print(attempt.outcome, attempt.provider, attempt.model, attempt.error)
```

Extraction understands OpenAI chat and Responses payloads, Anthropic Messages and Gemini `usageMetadata`.
Clients that report usage their own way use `explicit_usage(input_tokens=..., output_tokens=...)`.

## Inspect it from the shell

```bash
lbg status                                   # limits, spend, reservations, remaining
lbg usage --days 7                           # per-model and per-task totals, recent calls
lbg prices                                   # active catalogue with as_of / source
lbg check --provider openai --model gpt-4o-mini --input-tokens 2000   # exit 1 if it would be refused
lbg demo --calls 20 --workers 4              # offline: no keys, no network, temporary ledger
```

```
Model               Calls  Failed  Input  Output       Cost
mock/primary-large     12       2   2833    3466  $0.060489
mock/backup-small       4       0   1039    1252  $0.005841

Calls           20 on 4 worker thread(s)
Succeeded       16
Blocked         4
Fallbacks       4 (2 after a failure, 2 after a budget denial)
Estimated cost  $0.087732
Actual cost     $0.06633
Released        $0.021402
Daily budget    $0.0675
Remaining       $0.00117
```

## How it works

```
your code ──► BudgetGuard ──► reservation (SQLite, atomic) ──► your client ──► provider
                   │                                                │
                   └───────── settle: reported usage → cost ─────────┘
```

1. **Estimate.** Input tokens × the catalogue input rate, plus `max_output_tokens` at the output rate —
   deliberately a worst case. Cached input is priced separately when the catalogue defines a cache rate.
2. **Reserve.** Inside one `BEGIN IMMEDIATE` transaction: purge expired reservations, sum settled spend and
   live reservations for the current day and month window, insert the reservation only if both windows
   still fit. Otherwise raise `BudgetExceeded` and reserve nothing.
3. **Call.** You invoke whatever client you like. The library never touches the network.
4. **Settle.** The reported usage is priced and written in the same transaction that deletes the
   reservation, so a crash cannot double-count and a released reservation cannot be spent twice.

Costs are integer micro-units (`1 unit = 1_000_000 micros`) and rounding is upward, so a call is never
under-counted. A reservation is charged to the day and month it was taken in, even if it settles after
midnight. A reservation that is never settled expires after `reservation_ttl_seconds` and stops blocking the
budget.

## Supported scope and known limitations

- **Estimates are reconciled, not proven.** Cost is computed from the usage the provider reports. A provider
  that reports no usage leaves the call `unreconciled`: the estimate is booked and the record is flagged —
  never silently zero.
- **In-flight overruns are booked, not killed.** If a call's actual cost exceeds its reservation (a longer
  completion than `max_output_tokens`, or a price that changed under you), the full cost is recorded. The
  *next* call sees the true spend. The library does not terminate a request that is already in flight.
- **Cached tokens are only as good as the catalogue.** Prompt-cache reads are priced when a
  `cached_input_per_mtok` rate exists; cache *writes*, batch discounts, long-context surcharges, negotiated
  enterprise rates, free tiers and currency conversion are out of scope.
- **You maintain the prices.** Entries carry `as_of` and `source`; the shipped catalogue is illustrative.
  Prices change without notice and the ledger is only as accurate as the catalogue.
- **Subscription plans cannot be modelled.** A flat monthly fee has no per-token rate; there is nothing for
  this library to count.
- **Two windows, one timezone.** Daily and monthly only, in a single configured IANA timezone. Billing-cycle
  or per-project budgets are not implemented; run one guard (one ledger) per budget you need.
- **Not a security boundary.** It is an in-process accounting guard. A process that edits the ledger
  directly, or simply calls the provider without the guard, is not stopped. Provider-side hard limits remain
  the final backstop. `Ledger` is exported for tooling: `Ledger.settle` replaces *the reservation id*, not
  *a live reservation*, so budget enforcement lives in `Ledger.reserve` and `BudgetGuard` — direct `Ledger`
  users must reserve first.
- **Ledger paths and files.** A relative `db_path` is resolved against the configuration file's directory,
  so `..` deliberately reaches outside it. Symlinks are followed by SQLite, `check_db_path` is a best-effort
  pre-flight, and opening the database is the actual enforcement point. A newly created ledger file is given
  mode `0600`; an existing file keeps the mode it already has.
- **One process, one object.** `Reservation` and `BudgetGuard` are process-local and `Reservation` is not
  picklable. Share the ledger *file* between processes (as the concurrency tests do), never the object.
- **Reporting, not forecasting.** `lbg usage` summarises what was recorded; it does not project future spend.

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/ruff check . && .venv/bin/ruff format --check .
.venv/bin/mypy
.venv/bin/python -m pytest
.venv/bin/lbg demo --calls 20 --workers 4
```

CI runs the same commands on Linux (Python 3.11, 3.12, 3.13) and Windows (3.12) on every push, builds the
sdist and wheel, installs the wheel into a clean environment and runs the CLI from it. macOS (3.12) runs the
same suite in a separate workflow on a weekly schedule and on demand, because its hosted runners are queued
separately. All CI runs on GitHub-hosted runners.

## Contributing

Issues and pull requests are welcome. For anything beyond a small fix, open an issue first so the design can
be agreed before code is written. Please keep the runtime dependency list empty, add tests for behaviour
changes, and run the development commands above before opening a pull request. Security reports: see
[`SECURITY.md`](SECURITY.md).

## Licence

MIT — see [`LICENSE`](LICENSE). Third-party notices: [`NOTICE`](NOTICE).
