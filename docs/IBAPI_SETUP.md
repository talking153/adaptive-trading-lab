# Installing the official `ibapi` and measuring IB history depth

Read-only use only. This project never sends an order to Interactive Brokers.

## 1. Install the TWS API (official source, not PyPI)

`ibapi` is not published on PyPI by IBKR; packages with similar names there are
third-party repackagings. Install from the official installer:

1. Open <https://interactivebrokers.github.io/> and download
   **TWS API Stable for Windows** (an `.msi` file). Accept IBKR's licence there.
2. Run the installer. It creates `C:\TWS API\`.
3. Install the Python client into this project's environment (PowerShell, from
   the project root):

   ```powershell
   uv pip install "C:\TWS API\source\pythonclient"
   ```

4. Verify:

   ```powershell
   uv run --no-sync python -c "import ibapi; print(ibapi.__version__)"
   ```

Important: `ibapi` is deliberately not in `pyproject.toml` (its path is
machine-specific). A plain `uv sync` removes packages that are not in the lock
file, so after any `uv sync` repeat step 3. Use `uv run --no-sync ...` for the
commands below to avoid that.

## 2. Start IB Gateway in paper mode

1. Start **IB Gateway** (installed under `C:\Jts`) and log in with
   **Paper Trading** selected. Enter your credentials yourself.
2. In *Configure > Settings > API > Settings*:
   - enable **Enable ActiveX and Socket Clients**;
   - enable **Read-Only API** (recommended: the Gateway itself then refuses any order);
   - socket port **4002** (the paper default);
   - trusted IPs: `127.0.0.1`.
3. Historical futures data needs the relevant market-data subscription on the
   account (CME for MNQ/MES/NQ/ES, CBOT for ZN, CBOE indices for VIX).

Check the connection:

```powershell
uv run --no-sync adaptive-lab ib-check
```

`socket_reachable` and `official_ibapi_installed` must both be `true`.

## 3. Measure history depth (no bulk download)

```powershell
uv run --no-sync adaptive-lab factory futures-depth
```

This sends a few dozen small requests (head timestamps and two-day samples),
stays under IBKR's pacing limit, and writes
`reports/futures-history-depth.json`. It reports, for MNQ, MES, NQ, ES and ZN:
the oldest contract still served, which bar sizes exist on it, the usable
years of history, and the research years left after the 6-month holdout.
Only timestamps and row counts are stored.

The code refuses the live ports 4001 and 7496.

## What IBKR documents about the limits

- Expired futures are served only for **two years after their expiry**.
- A continuous future (`CONTFUT`) must be requested with an empty end time, so
  it cannot be paged backwards; how deep it goes must be measured.
- More than 60 historical requests in ten minutes is a pacing violation.

Sources:
<https://www.interactivebrokers.com/docs/tws-api/contracts/futures>,
<https://www.interactivebrokers.com/docs/tws-api/doc/md/market-data-limitations.md>,
<https://www.interactivebrokers.com/campus/ibkr-quant-news/ibkr-api-historical-data-how-to-download-bars-without-pacing-violations/>.
