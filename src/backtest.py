from __future__ import annotations

import contextlib
import io
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")
CACHE_DIR = Path("cache_nse_pair_matcher")
CACHE_DIR.mkdir(exist_ok=True)

HORIZON = 4                 # bars a trade is held
MIN_EDGE = 0.2              # expected gap move (in sigmas) needed to trade
CAPITAL_PER_LEG = 100_000   # rupees put into each leg
COST_PCT = 0.001            # rough buy+sell cost, as a fraction of trade value
MAX_TRADES_PER_DAY = 1      # pair round trips; 1 = two transactions per stock

STATE_NAMES_17 = {
    0: "ANCHOR_LOCK",
    1: "POS_STRETCH_FADE",
    2: "POS_BREAKOUT_RUN",
    3: "POS_REVERT_IN",
    4: "POS_EXHAUSTION",
    5: "NEG_STRETCH_BOUNCE",
    6: "NEG_BREAKDOWN_RUN",
    7: "NEG_REVERT_IN",
    8: "NEG_EXHAUSTION",
    9: "BULL_CROSS_AB",
    10: "BEAR_CROSS_AB",
    11: "MEAN_SQUEEZE",
    12: "WHIPSAW_CHOP",
    13: "EXTREME_POS_TAIL",
    14: "EXTREME_NEG_TAIL",
    15: "TREND_ANCHOR_UP",
    16: "TREND_ANCHOR_DOWN",
}

STATE_PRIOR_DIR_17 = {
    0: 0, 1: -1, 2: 1, 3: -1, 4: -1,
    5: 1, 6: -1, 7: 1, 8: 1,
    9: 1, 10: -1, 11: 0, 12: 0,
    13: -1, 14: 1, 15: 1, 16: -1,
}


@dataclass(frozen=True)
class ReplayWindow:
    reference_ist: datetime
    replay_monday_ist: datetime
    replay_friday_end_ist: datetime
    history_end_ist: datetime
    history_start_ist: datetime


def compute_no_leakage_windows(
    ref_dt: Optional[datetime] = None,
    history_years: int = 1,
) -> ReplayWindow:
    now_ist = datetime.now(IST) if ref_dt is None else (
        ref_dt.astimezone(IST) if ref_dt.tzinfo else ref_dt.replace(tzinfo=IST)
    )
    current_monday = (now_ist - timedelta(days=now_ist.weekday())).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    target_monday = current_monday - timedelta(weeks=2)
    target_friday_end = target_monday + timedelta(days=4, hours=23, minutes=59, seconds=59)
    history_end = target_monday - timedelta(seconds=1)
    requested_start = history_end - timedelta(days=365 * history_years)
    history_start = max(requested_start, now_ist - timedelta(days=720))

    return ReplayWindow(now_ist, target_monday, target_friday_end, history_end, history_start)


def default_top150_catalog() -> pd.DataFrame:
    catalog_path = CACHE_DIR / "nse_top150_catalog.csv"
    if catalog_path.exists():
        df = pd.read_csv(catalog_path)
        df["ticker"] = df["ticker"].str.strip().str.upper()
        return df

    groups = {
        ("Energy", "Integrated Oil & Gas"): [
            ("RELIANCE", "Reliance Industries"), ("ONGC", "ONGC"),
            ("IOC", "Indian Oil"), ("BPCL", "BPCL")],
        ("Financials", "Private Banks"): [
            ("HDFCBANK", "HDFC Bank"), ("ICICIBANK", "ICICI Bank"),
            ("AXISBANK", "Axis Bank"), ("KOTAKBANK", "Kotak Mahindra Bank"),
            ("INDUSINDBK", "IndusInd Bank")],
        ("Financials", "PSU Banks"): [
            ("SBIN", "State Bank of India"), ("BANKBARODA", "Bank of Baroda"),
            ("PNB", "Punjab National Bank")],
        ("Financials", "NBFC"): [
            ("BAJFINANCE", "Bajaj Finance"), ("BAJAJFINSV", "Bajaj Finserv")],
        ("IT", "IT Services"): [
            ("TCS", "TCS"), ("INFY", "Infosys"), ("WIPRO", "Wipro"),
            ("HCLTECH", "HCL Technologies"), ("TECHM", "Tech Mahindra")],
        ("Industrials", "Engineering & Infra"): [
            ("LT", "Larsen & Toubro"), ("SIEMENS", "Siemens India"), ("ABB", "ABB India")],
        ("Healthcare", "Pharmaceuticals"): [
            ("SUNPHARMA", "Sun Pharma"), ("CIPLA", "Cipla"), ("DRREDDY", "Dr. Reddy's Labs")],
        ("FMCG", "Consumer Staples"): [
            ("HINDUNILVR", "Hindustan Unilever"), ("ITC", "ITC"), ("NESTLEIND", "Nestle India")],
        ("Auto", "Automobiles"): [
            ("TMPV", "Tata Motors PV"), ("M&M", "Mahindra & Mahindra"), ("MARUTI", "Maruti Suzuki")],
        ("Telecom", "Telecom Services"): [("BHARTIARTL", "Bharti Airtel")],
    }
    rows = [
        (f"{symbol}.NS", name, domain, category)
        for (domain, category), members in groups.items()
        for symbol, name in members
    ]
    df = pd.DataFrame(rows, columns=["ticker", "name", "domain", "category"])
    df.to_csv(catalog_path, index=False)
    return df


def resolve_user_company(query: str, catalog: pd.DataFrame) -> Optional[pd.Series]:
    q = query.strip().lower()
    if not q:
        return None
    exact = catalog[
        (catalog["ticker"].str.lower() == q)
        | (catalog["ticker"].str.lower() == f"{q}.ns")
        | (catalog["name"].str.lower() == q)
    ]
    if not exact.empty:
        return exact.iloc[0]
    contains = catalog[
        catalog["ticker"].str.lower().str.contains(q, regex=False)
        | catalog["name"].str.lower().str.contains(q, regex=False)
    ]
    return None if contains.empty else contains.iloc[0]


def _to_ist_index(idx: pd.Index) -> pd.DatetimeIndex:
    dt_idx = pd.to_datetime(idx)
    if dt_idx.tz is None:
        dt_idx = dt_idx.tz_localize("UTC")
    return dt_idx.tz_convert(IST)


def _download_closes(tickers: List[str], start: str, end: str, interval: str) -> pd.DataFrame:
    """Close prices, one column per ticker, indexed in IST."""
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        raw = yf.download(
            tickers=tickers, start=start, end=end, interval=interval,
            auto_adjust=False, progress=False,
        )
    if raw is None or raw.empty:
        return pd.DataFrame()
    close = raw["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    close = close.dropna(axis=1, how="all")
    close.index = _to_ist_index(close.index)
    return close


def fetch_hourly_close_cached(
    tickers: List[str],
    window: ReplayWindow,
    force_refresh: bool = False,
) -> pd.DataFrame:
    cache_file = CACHE_DIR / (
        f"hourly_close_{window.history_start_ist:%Y%m%d}_{window.history_end_ist:%Y%m%d}.pkl"
    )
    cached = pd.DataFrame()
    if cache_file.exists() and not force_refresh:
        cached = pd.read_pickle(cache_file)

    missing = [t for t in tickers if t not in cached.columns]
    if missing:
        start = window.history_start_ist.strftime("%Y-%m-%d")
        end = (window.history_end_ist + timedelta(days=1)).strftime("%Y-%m-%d")
        for i in range(0, len(missing), 25):
            close = _download_closes(missing[i : i + 25], start, end, "1h")
            if close.empty:
                continue
            close = close[close.index <= window.history_end_ist]
            cached = pd.concat([cached, close], axis=1)
        if not cached.empty:
            cached.to_pickle(cache_file)
    return cached


def compute_pattern_score_0_to_100(
    base_series: pd.Series,
    cand_series: pd.Series,
    min_overlap_bars: int = 120,
) -> Optional[Tuple[float, Dict[str, float]]]:
    aligned = pd.concat(
        [base_series.rename("a"), cand_series.rename("b")], axis=1, join="inner"
    ).dropna()
    if len(aligned) < min_overlap_bars:
        return None

    a = aligned["a"].astype(float)
    b = aligned["b"].astype(float)
    if (a <= 0).any() or (b <= 0).any():
        return None

    a_norm = (a / a.iloc[0]) * 100.0
    b_norm = (b / b.iloc[0]) * 100.0
    price_corr = float(np.nan_to_num(a_norm.corr(b_norm)))
    ret_a = np.log(a / a.shift(1)).dropna()
    ret_b = np.log(b / b.shift(1)).dropna()
    ret_corr = float(np.nan_to_num(ret_a.corr(ret_b)))
    rmse_norm = float(np.sqrt(np.mean((a_norm.values - b_norm.values) ** 2)))
    shape_sim = 1.0 / (1.0 + rmse_norm / 25.0)

    raw_score = 0.50 * (price_corr + 1) / 2 + 0.30 * (ret_corr + 1) / 2 + 0.20 * shape_sim
    score_100 = round(float(np.clip(raw_score * 100.0, 0.0, 100.0)), 2)
    return score_100, {
        "overlap_bars": float(len(aligned)),
        "price_corr": round(price_corr, 3),
        "ret_corr": round(ret_corr, 3),
        "rmse_norm": round(rmse_norm, 2),
    }


def find_best_pair_match(
    selected_row: pd.Series,
    catalog: pd.DataFrame,
    prices_1h: pd.DataFrame,
) -> Optional[Dict]:
    base_ticker = selected_row["ticker"]
    if base_ticker not in prices_1h.columns:
        return None
    base_series = prices_1h[base_ticker].dropna()

    others = catalog[catalog["ticker"] != base_ticker]
    pool = others[
        (others["domain"] == selected_row["domain"])
        & (others["category"] == selected_row["category"])
    ]
    scope_used = "domain+category"
    if pool.empty:
        pool, scope_used = others[others["domain"] == selected_row["domain"]], "domain-only"
    if pool.empty:
        pool, scope_used = others, "top150-fallback"

    best: Optional[Dict] = None
    for _, row in pool.iterrows():
        if row["ticker"] not in prices_1h.columns:
            continue
        scored = compute_pattern_score_0_to_100(base_series, prices_1h[row["ticker"]].dropna())
        if scored and (best is None or scored[0] > best["score"]):
            best = {**row.to_dict(), "scope_used": scope_used,
                    "score": scored[0], "metrics": scored[1]}
    return best


def fetch_replay_15m(
    leg_a: str,
    leg_b: str,
    monday: datetime,
    friday_end: datetime,
) -> pd.DataFrame:
    close = _download_closes(
        [leg_a, leg_b],
        (monday - timedelta(days=1)).strftime("%Y-%m-%d"),
        (friday_end + timedelta(days=2)).strftime("%Y-%m-%d"),
        "15m",
    )
    if leg_a not in close.columns or leg_b not in close.columns:
        return pd.DataFrame()
    aligned = close[[leg_a, leg_b]].dropna()
    aligned.columns = ["A", "B"]
    # Only the target week. No silent fallback to other dates.
    return aligned[(aligned.index >= monday) & (aligned.index <= friday_end)]


def compute_replay_metrics(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    out = df.copy()
    out["norm_A"] = (out["A"] / out["A"].iloc[0]) * 100.0
    out["norm_B"] = (out["B"] / out["B"].iloc[0]) * 100.0
    out["mu_A"] = out["norm_A"].rolling(window, min_periods=1).mean()
    out["mu_B"] = out["norm_B"].rolling(window, min_periods=1).mean()
    out["mu_AB"] = 0.5 * (out["mu_A"] + out["mu_B"])
    out["gap"] = out["norm_A"] - out["norm_B"]
    out["mu_gap"] = out["mu_A"] - out["mu_B"]
    out["tension"] = out["gap"] - out["mu_gap"]

    # No backfill: early bars are marked not ready instead of borrowing future values
    sigma_g = out["gap"].rolling(window, min_periods=5).std()
    sigma_ab = out["mu_AB"].diff().rolling(window, min_periods=5).std()
    out["ready"] = (sigma_g > 0) & (sigma_ab > 0)
    sigma_g = sigma_g.fillna(1.0).replace(0, 1.0)
    sigma_ab = sigma_ab.fillna(0.25).replace(0, 0.25)

    out["z_gap"] = out["tension"] / sigma_g
    out["d_gap"] = out["gap"].diff().fillna(0.0)
    out["dz_gap"] = out["d_gap"] / sigma_g
    out["v_ab"] = out["mu_AB"].diff().fillna(0.0) / sigma_ab
    out["sigma_g"] = sigma_g
    return out


def classify_17_state(row: pd.Series, prev_row: Optional[pd.Series], prev2_row: Optional[pd.Series]) -> int:
    z = float(row["z_gap"])
    tension = float(row["tension"])
    dz = float(row["dz_gap"])
    v_ab = float(row["v_ab"])
    mu_gap = float(row["mu_gap"])

    crossed_up = crossed_down = whipsaw = False
    if prev_row is not None:
        prev_mu_gap = float(prev_row["mu_gap"])
        crossed_up = prev_mu_gap <= 0.0 < mu_gap
        crossed_down = prev_mu_gap >= 0.0 > mu_gap
        if prev2_row is not None:
            d0 = float(prev2_row["d_gap"])
            d1 = float(prev_row["d_gap"])
            d2 = float(row["d_gap"])
            whipsaw = (d0 * d1 < 0) and (d1 * d2 < 0)

    if z >= 2.5:
        return 13
    if z <= -2.5:
        return 14
    if crossed_up and v_ab > 0:
        return 9
    if crossed_down and v_ab < 0:
        return 10
    if whipsaw:
        return 12
    if z >= 1.75 and dz < 0 and v_ab <= 0:
        return 4
    if z <= -1.75 and dz > 0 and v_ab >= 0:
        return 8
    if z >= 0.5:
        if tension > 0 and dz > 0 and v_ab > 0:
            return 2
        if tension < 0 and dz < 0:
            return 3
        return 1
    if z <= -0.5:
        if tension < 0 and dz < 0 and v_ab < 0:
            return 6
        if tension > 0 and dz > 0:
            return 7
        return 5
    if abs(mu_gap) < 0.25 and abs(z) < 1.0 and abs(dz) > 0.8:
        return 11
    if abs(z) < 1.2 and v_ab > 0.9:
        return 15
    if abs(z) < 1.2 and v_ab < -0.9:
        return 16
    return 0


def add_states(data: pd.DataFrame) -> pd.DataFrame:
    data["state_17"] = [
        classify_17_state(
            data.iloc[i],
            data.iloc[i - 1] if i > 0 else None,
            data.iloc[i - 2] if i > 1 else None,
        )
        for i in range(len(data))
    ]
    return data


class PredictionCallingEngine17:
    """Learns, per state, the average gap move over the next `horizon` bars, in sigmas."""

    def __init__(self, horizon: int = HORIZON, prior_strength: float = 6.0, min_edge: float = MIN_EDGE):
        self.horizon = horizon
        self.prior_strength = prior_strength
        self.min_edge = min_edge
        self.state_n = {s: 0 for s in range(17)}
        self.state_sum_y = {s: 0.0 for s in range(17)}
        self.open_trade: Optional[Dict] = None
        self.graded_calls: List[Dict] = []

    def learn(self, state: int, move_in_sigmas: float) -> None:
        self.state_n[state] += 1
        self.state_sum_y[state] += move_in_sigmas

    def expected_move(self, state: int) -> float:
        prior_y = STATE_PRIOR_DIR_17[state] * 0.45
        return (self.state_sum_y[state] + self.prior_strength * prior_y) / (
            self.state_n[state] + self.prior_strength
        )

    def accuracy_summary(self) -> Tuple[int, int, float, float]:
        total = len(self.graded_calls)
        if total == 0:
            return 0, 0, 0.0, 0.0
        wins = sum(1 for c in self.graded_calls if c["correct"])
        pnl = sum(c["pnl"] for c in self.graded_calls)
        return wins, total, 100.0 * wins / total, pnl


def learn_from_bar(engine: PredictionCallingEngine17, data: pd.DataFrame, idx: int) -> None:
    """Learn from the bar `horizon` bars ago, whose outcome is now known."""
    j = idx - engine.horizon
    if j < 0 or not data["ready"].iat[j] or data.index[j].date() != data.index[idx].date():
        return
    move = (data["gap"].iat[idx] - data["gap"].iat[j]) / data["sigma_g"].iat[j]
    engine.learn(int(data["state_17"].iat[j]), float(move))


def execute_17_state_trades(
    engine: PredictionCallingEngine17,
    data: pd.DataFrame,
    idx: int,
) -> Tuple[Optional[Dict], Optional[Dict]]:
    """Process one bar and return (opened_trade, closed_trade)."""
    learn_from_bar(engine, data, idx)
    ts = data.index[idx]
    price_a, price_b = float(data["A"].iat[idx]), float(data["B"].iat[idx])

    trade = engine.open_trade
    if trade is not None:
        if idx < trade["exit_idx"]:
            return None, None
        gross = trade["pred_dir"] * (
            trade["qty_a"] * (price_a - trade["entry_a"])
            - trade["qty_b"] * (price_b - trade["entry_b"])
        )
        cost = COST_PCT * (
            trade["qty_a"] * trade["entry_a"] + trade["qty_b"] * trade["entry_b"]
        )
        done = {**trade, "exit_ts": ts, "exit_a": price_a, "exit_b": price_b,
                "pnl": gross - cost, "correct": gross - cost > 0}
        engine.graded_calls.append(done)
        engine.open_trade = None
        return None, done  # no new entry on the exit bar

    if sum(t["ts"].date() == ts.date() for t in engine.graded_calls) >= MAX_TRADES_PER_DAY:
        return None, None

    exit_idx = idx + engine.horizon
    # Trade only when warmed up and the exit falls on the same day
    if not data["ready"].iat[idx] or exit_idx >= len(data) or data.index[exit_idx].date() != ts.date():
        return None, None

    edge = engine.expected_move(int(data["state_17"].iat[idx]))
    qty_a, qty_b = int(CAPITAL_PER_LEG // price_a), int(CAPITAL_PER_LEG // price_b)
    if abs(edge) < engine.min_edge or qty_a == 0 or qty_b == 0:
        return None, None

    engine.open_trade = {
        "ts": ts, "entry_idx": idx, "exit_idx": exit_idx,
        "pred_dir": 1 if edge > 0 else -1,
        "entry_a": price_a, "entry_b": price_b,
        "qty_a": qty_a, "qty_b": qty_b,
    }
    return engine.open_trade, None


def warm_up(engine: PredictionCallingEngine17, leg_a: str, leg_b: str, replay_monday: datetime) -> int:
    """Learn from up to a year of 1h bars that end before the replay week."""
    start = max(replay_monday - timedelta(days=365), datetime.now(IST) - timedelta(days=720))
    close = _download_closes(
        [leg_a, leg_b],
        start.strftime("%Y-%m-%d"),
        replay_monday.strftime("%Y-%m-%d"),  # end date is excluded
        "1h",
    )
    if leg_a not in close.columns or leg_b not in close.columns:
        return 0
    close = close[[leg_a, leg_b]].dropna()
    close.columns = ["A", "B"]
    close = close[close.index < replay_monday]

    for _, week in close.groupby(pd.Grouper(freq="W")):
        if len(week) < 10:
            continue
        data = add_states(compute_replay_metrics(week))
        for i in range(len(data)):
            learn_from_bar(engine, data, i)
    return sum(engine.state_n.values())


def _record_leg_actions(
    action_log: List[Dict], leg_a: str, leg_b: str, trade: Dict, is_exit: bool
) -> None:
    long_a = (trade["pred_dir"] == 1) != is_exit  # exits reverse the entry side
    prefix = "exit" if is_exit else "entry"
    ts = trade["exit_ts"] if is_exit else trade["ts"]
    for leg, key, buy in ((leg_a, "a", long_a), (leg_b, "b", not long_a)):
        action_log.append({
            "ts": ts, "leg": leg, "side": "BUY" if buy else "SELL",
            "qty": trade[f"qty_{key}"], "price": trade[f"{prefix}_{key}"],
            "phase": prefix,
        })


def print_chronological_ledger(action_log: List[Dict], engine: PredictionCallingEngine17) -> None:
    if not action_log:
        print("\noperation quitted.")
        return
    print("\n---Trade Actions ---")
    for item in action_log:
        verb = "Bought" if item["side"] == "BUY" else "Sold"
        print(f"{verb} {item['qty']} of {item['leg']} at {item['price']:.2f} "
              f"({item['ts']:%a %H:%M}, {item['phase']})")
    _, total, win_rate, pnl = engine.accuracy_summary()
    print(f"\nClosed Pairs Trades : {total} (Win Rate: {win_rate:.1f}%)")
    print(f"Net P&L after costs : {pnl:+.2f} INR")


def monitor_locked_pair(
    lock_path: Path = CACHE_DIR / "locked_pair.json",
    replay_minutes: float = 1.0,
    batch_mode: bool = False,
    save_chart_path: Optional[Path] = None,
    use_warm_up: bool = True,
) -> None:
    if not lock_path.exists():
        print(f"No locked pair found at {lock_path}.")
        return

    locked = json.loads(lock_path.read_text(encoding="utf-8"))
    leg_a, leg_b = locked["leg_a"], locked["leg_b"]
    monday = datetime.fromisoformat(locked["replay_monday_ist"])
    friday_end = datetime.fromisoformat(locked["replay_friday_end_ist"])

    raw_df = fetch_replay_15m(leg_a, leg_b, monday, friday_end)
    if raw_df.empty:
        print(f"No 15m data for {leg_a}/{leg_b} in the week of {monday:%Y-%m-%d}.")
        return

    data = add_states(compute_replay_metrics(raw_df))
    engine = PredictionCallingEngine17()
    if use_warm_up:
        print(f"Warm-up samples from history: {warm_up(engine, leg_a, leg_b, monday)}")
    #print(f" s_rows loaded: {len(data)} | {data.index.min()} -> {data.index.max()}")

    x_idx = np.arange(len(data))
    labels = [ts.strftime("%a %H:%M") for ts in data.index]

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(12, 7.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]}
    )
    fig.suptitle(f"NSE Pairs Replay: {leg_a} / {leg_b} (17-State Engine)")

    specs = [("norm_A", f"{leg_a} (norm)", "-"), ("norm_B", f"{leg_b} (norm)", "-"),
             ("mu_A", "mu_A", "--"), ("mu_B", "mu_B", "--"), ("mu_AB", "mu_AB", ":")]
    lines = {col: ax_top.plot([], [], style, label=label)[0] for col, label, style in specs}
    lines["gap"] = ax_bot.plot([], [], label="Gap (A - B)")[0]
    lines["mu_gap"] = ax_bot.plot([], [], "--", label="Mean Gap")[0]

    markers = {
        ("BUY", leg_a): ax_top.scatter([], [], marker="^", s=65, zorder=6, label=f"BUY {leg_a}"),
        ("SELL", leg_a): ax_top.scatter([], [], marker="v", s=65, zorder=6, label=f"SELL {leg_a}"),
        ("BUY", leg_b): ax_top.scatter([], [], marker="P", s=65, zorder=6, label=f"BUY {leg_b}"),
        ("SELL", leg_b): ax_top.scatter([], [], marker="X", s=65, zorder=6, label=f"SELL {leg_b}"),
        "HIT": ax_bot.scatter([], [], marker="o", color="green", zorder=5, label="HIT"),
        "MISS": ax_bot.scatter([], [], marker="x", color="red", zorder=5, label="MISS"),
    }
    points: Dict = {key: [] for key in markers}

    status_text = ax_top.text(
        0.01, 0.03, "", transform=ax_top.transAxes, fontsize=8.5,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
    )
    ax_top.set_ylabel("Normalized Price (100 = Open)")
    ax_bot.set_ylabel("Gap")
    ax_bot.axhline(0.0, color="gray", linewidth=0.8)
    for ax in (ax_top, ax_bot):
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", ncol=4, fontsize=8)

    ax_top.set_xlim(0, max(len(data) - 1, 1))
    norms = data[["norm_A", "norm_B", "mu_AB"]]
    ax_top.set_ylim(min(norms.min().min(), 95.0) - 1, max(norms.max().max(), 105.0) + 1)
    g_abs = float(max(data["gap"].abs().max(), data["mu_gap"].abs().max(), 1.0))
    ax_bot.set_ylim(-g_abs * 1.15, g_abs * 1.15)

    step = max(len(labels) // 12, 1)
    ax_bot.set_xticks(x_idx[::step])
    ax_bot.set_xticklabels(labels[::step], rotation=25, ha="right")

    action_log: List[Dict] = []
    progress = {"frame": 0, "printed": False}
    timer = None

    def finish() -> None:
        if not progress["printed"]:
            progress["printed"] = True
            print_chronological_ledger(action_log, engine)

    def step_frame() -> None:
        frame = progress["frame"]
        if frame >= len(data):
            if timer is not None:
                timer.stop()
            finish()
            return

        for col, line in lines.items():
            line.set_data(x_idx[: frame + 1], data[col].values[: frame + 1])

        opened, closed = execute_17_state_trades(engine, data, frame)
        for trade, is_exit in ((closed, True), (opened, False)):
            if trade is None:
                continue
            _record_leg_actions(action_log, leg_a, leg_b, trade, is_exit)
            for item in action_log[-2:]:
                col = "norm_A" if item["leg"] == leg_a else "norm_B"
                points[(item["side"], item["leg"])].append((frame, data[col].iat[frame]))
            if is_exit:
                points["HIT" if trade["correct"] else "MISS"].append((frame, data["gap"].iat[frame]))

        for key, scatter in markers.items():
            if points[key]:
                scatter.set_offsets(np.array(points[key]))

        wins, total, acc, pnl = engine.accuracy_summary()
        state = int(data["state_17"].iat[frame])
        status_text.set_text(
            f"Bar {frame + 1}/{len(data)} ({labels[frame]}) | S{state}:{STATE_NAMES_17[state]} | "
            f"Score: {wins}/{total} ({acc:.1f}%) | Net P&L: {pnl:+.2f} INR"
        )
        progress["frame"] += 1
        if not batch_mode:
            fig.canvas.draw_idle()

    plt.tight_layout()

    if batch_mode:
        while progress["frame"] < len(data):
            step_frame()
        finish()
        if save_chart_path is not None:
            fig.savefig(save_chart_path, dpi=150, bbox_inches="tight")
            print(f"Saved chart to {save_chart_path}")
        plt.close(fig)
        return

    interval_ms = max(int(replay_minutes * 60_000 / len(data)), 50)
    timer = fig.canvas.new_timer(interval=interval_ms)
    timer.add_callback(step_frame)
    timer.start()
    step_frame()
    plt.show()
    finish()


def main() -> None:
    catalog = default_top150_catalog()
    window = compute_no_leakage_windows(history_years=1)

    #print(f"Date: {window.reference_ist:%Y-%m-%d %H:%M}")
    #print(f"simulation : {window.replay_monday_ist:%Y-%m-%d} -> {window.replay_friday_end_ist:%Y-%m-%d}")
    #print(f"feeded data year: {window.history_start_ist:%Y-%m-%d} -> {window.history_end_ist:%Y-%m-%d}\n")

    user_input = input("Enter company name: ").strip()
    selected = resolve_user_company(user_input, catalog)
    if selected is None:
        print(f"Could not find '{user_input}' in the catalog.")
        return

    print(f"\nSelected: {selected['name']} ({selected['ticker']}) | {selected['domain']} / {selected['category']}")
    print("processing...")
    prices_1h = fetch_hourly_close_cached(catalog["ticker"].tolist(), window)
    if prices_1h.empty:
        print("No 1h price data returned.")
        return

    match = find_best_pair_match(selected, catalog, prices_1h)
    if match is None:
        print("No pair match with enough overlapping 1h bars was found.")
        return

    print("\n--- Best Pair Match ---")
    print(f"Company      : {match['name']} ({match['ticker']})")
    print(f"Domain/Cat   : {match['domain']} / {match['category']} [scope: {match['scope_used']}]")
    print(f"Pattern Score: {match['score']} / 100")
    print(f"Details      : {match['metrics']}")

    if input("\nWould you like to lock this pair? (y/n): ").strip().lower() not in {"y", "yes"}:
        print("Pair not locked.")
        return

    locked = {
        "replay_monday_ist": window.replay_monday_ist.isoformat(),
        "replay_friday_end_ist": window.replay_friday_end_ist.isoformat(),
        "leg_a": selected["ticker"],
        "leg_b": match["ticker"],
        "match_score": match["score"],
    }
    lock_path = CACHE_DIR / "locked_pair.json"
    lock_path.write_text(json.dumps(locked, indent=2), encoding="utf-8")
    print(f"Locked pair: {selected['ticker']} <-> {match['ticker']}")

    mode = input("Run mode: (a)animated, (b)batch, or (n)none? [a/b/n]: ").strip().lower()
    if mode == "a":
        monitor_locked_pair(lock_path)
    elif mode == "b":
        monitor_locked_pair(lock_path, batch_mode=True,
                            save_chart_path=CACHE_DIR / "replay_summary.png")


if __name__ == "__main__":
    main()
