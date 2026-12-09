# Examples

Every example runs offline: no API key, no network, no billing. They use a
temporary ledger, so your real ledger and configuration are untouched.

From the repository root, with the package installed (`pip install -e ".[dev]"`):

```bash
python examples/quickstart.py
python examples/fallback_and_report.py
```

| Example | Shows |
|---|---|
| `quickstart.py` | guard one call around your existing client, settle the real cost, refuse an unaffordable call |
| `fallback_and_report.py` | provider failure, fallback chain, per-model report, unpriced-model error, exhausted chain |

To use the library for real, copy `lbg init`'s output into your project, replace
the sample prices with your provider's current rates, then wire `guard.charge(...)`
around the call site you already have.
