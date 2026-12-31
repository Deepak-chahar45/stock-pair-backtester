import numpy as np
import pandas as pd
import yfinance as yf
from statsmodels.tsa.stattools import coint


def load_close_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    data = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    close = data["Close"] if isinstance(data.columns, pd.MultiIndex) else data
    return close.dropna(how="any")


def run_pairs_backtest(
    ticker_a: str = "HDFCBANK.NS",
    ticker_b: str = "ICICIBANK.NS",
    start: str = "2020-01-01",
    end: str = "2026-12-31",
    window: int = 60,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    cost_bps: float = 10.0,
) -> dict:
    prices = load_close_prices([ticker_a, ticker_b], start=start, end=end)
    log_p = np.log(prices[[ticker_a, ticker_b]])

    _, p_value, _ = coint(log_p[ticker_a], log_p[ticker_b])

    cov = log_p[ticker_a].rolling(window).cov(log_p[ticker_b])
    var = log_p[ticker_b].rolling(window).var()
    beta = (cov / var).shift(1)

    spread = log_p[ticker_a] - beta * log_p[ticker_b]
    mean = spread.rolling(window).mean()
    std = spread.rolling(window).std().replace(0, np.nan)
    z_score = (spread - mean) / std

    position = pd.Series(0.0, index=prices.index)
    position[z_score < -entry_z] = 1.0
    position[z_score > entry_z] = -1.0
    position[z_score.abs() < exit_z] = 0.0
    position = position.ffill().fillna(0.0)

    executed_pos = position.shift(1).fillna(0.0)

    ret_a = log_p[ticker_a].diff().fillna(0.0)
    ret_b = log_p[ticker_b].diff().fillna(0.0)
    spread_ret = ret_a - beta.fillna(0.0) * ret_b

    turnover = executed_pos.diff().abs().fillna(0.0)
    costs = turnover * (cost_bps / 10000.0)

    gross_pnl = executed_pos * spread_ret
    net_pnl = gross_pnl - costs

    cum_net = net_pnl.cumsum()
    sharpe = np.sqrt(252) * net_pnl.mean() / (net_pnl.std() + 1e-9)
    drawdown = cum_net - cum_net.cummax()
    max_dd = drawdown.min()

    return {
        "pair": f"{ticker_a} / {ticker_b}",
        "coint_pvalue": round(float(p_value), 4),
        "total_net_log_return": round(float(cum_net.iloc[-1]), 4),
        "sharpe_approx": round(float(sharpe), 2),
        "max_drawdown_log": round(float(max_dd), 4),
        "trades_turnover": round(float(turnover.sum()), 2),
    }


if __name__ == "__main__":
    summary = run_pairs_backtest()
    for key, value in summary.items():
        print(f"{key}: {value}")
