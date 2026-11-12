# Pine export checks

| File | Compiles in TradingView | Trade parity with the Python engine |
|---|---|---|
| `synthetic_orb30_compile_check.pine` | Yes: confirmed by the owner on 2026-11-12 | UNVERIFIED: no TradingView trade list compared yet |

Compiling proves only that the script is valid Pine v6. It says nothing about
whether its trades match the engine's; that needs a TradingView trade list and
the same bars run through `factory.pine_export.parity_report`.
