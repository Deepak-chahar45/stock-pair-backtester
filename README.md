# NSE Pairs Trading Simulator & 17-State Calling Engine

An automated, no-leakage pairs trading simulator for NSE large-cap equities. It matches a selected stock against its closest historical peer using 1-hour price and return similarity, warms up a 17-state geometric classification engine on strictly pre-replay data, and runs a causal 15-minute walk-forward replay with dual-leg execution, transaction costs, and P&L tracking.

## Features

* **No-Leakage Windowing:** Reserves a target replay week (two weeks prior to the current Monday in IST) and restricts peer matching and engine warm-up strictly to the 1-year historical window ending before that replay week.
* **Peer Matching (0–100 Score):** Ranks candidates within the same domain/category (with domain-only and full-catalog fallbacks) using normalized price correlation (50%), log-return correlation (30%), and normalized RMSE shape similarity (20%).
* **17-State Geometric Engine:** Classifies normalized price spread (`norm_A - norm_B`), rolling tension, gap velocity, and crossover signals into 17 discrete states and learns each state's expected `horizon`-bar gap move in sigmas.
* **Realistic Execution & Risk Controls:**
  * Capital-balanced leg sizing (`CAPITAL_PER_LEG = 100,000` INR per leg).
  * Configurable round-trip cost (`COST_PCT = 0.001`).
  * Intraday-only exits (no overnight carryover) and `MAX_TRADES_PER_DAY` cap.
  * Separate per-leg scatter markers (`BUY`/`SELL` for each stock) on their respective curves.
* **Dual Run Modes:** Watch a paced 1-minute animated replay or run instant batch mode with automatic PNG chart export (`cache_nse_pair_matcher/replay_summary.png`).

## Setup

1. **Install Python 3.9+** (required for built-in `zoneinfo`).
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the simulator:**
   ```bash
   python newnew.py
   ```

## Usage

1. Enter a company name or NSE ticker when prompted (e.g., `HDFC Bank`, `TCS`, or `RELIANCE.NS`).
2. Review the top peer match, pattern score, and similarity metrics.
3. Enter `y` to lock the pair into `cache_nse_pair_matcher/locked_pair.json`.
4. Choose a run mode:
   * **`a` (animated):** Opens the live-style 1-minute bar-by-bar replay window.
   * **`b` (batch):** Runs instantly, prints the chronological trade ledger and net P&L, and saves `cache_nse_pair_matcher/replay_summary.png`.
   * **`n` (none):** Saves the locked pair and exits.

## Configuration

Key parameters live at the top of `newnew.py`:

| Constant | Default | Description |
| :--- | :--- | :--- |
| `HORIZON` | `4` | Number of bars a trade is held before exit |
| `MIN_EDGE` | `0.2` | Minimum expected gap move (in sigmas) required to enter |
| `CAPITAL_PER_LEG` | `100_000` | Capital allocated to each leg (INR) |
| `COST_PCT` | `0.001` | Estimated round-trip transaction cost fraction |
| `MAX_TRADES_PER_DAY` | `1` | Maximum pair round trips allowed per trading day |

## Project Cache

Running the script creates a local `cache_nse_pair_matcher/` directory containing:
* `nse_top150_catalog.csv` — Default NSE ticker catalog with domain and category metadata.
* `hourly_close_<start>_<end>.pkl` — Cached 1-hour historical close prices.
* `locked_pair.json` — Most recently locked pair and replay window timestamps.
* `replay_summary.png` — Static chart output generated in batch mode.

## Disclaimer

Short legs are modeled theoretically as spread entries and do not reflect broker margin requirements, live NSE cash-delivery restrictions, or real-time order slippage. The 1 year previous data to create the relation and a very short period of time eg. 1 trade per day makes it very difficult to make right calls most of the times. 
