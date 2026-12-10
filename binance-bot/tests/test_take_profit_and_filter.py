import numpy as np
import pandas as pd
import pytest

from bot.backtest import run_backtest
from bot.strategies.ema_cross import BUY, SELL, compute_signals

FEE = 0.001
STAKE = 10.0


def make_df(opens, highs=None, lows=None, closes=None):
    n = len(opens)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame({
        "open": opens,
        "high": highs if highs is not None else opens,
        "low": lows if lows is not None else opens,
        "close": closes if closes is not None else opens,
        "volume": 1.0,
    }, index=idx)


def sig(n, **at):
    s = np.zeros(n, dtype=np.int8)
    for k, v in at.items():
        s[int(k[1:])] = v
    return s


def test_take_profit_fills_at_tp_price():
    df = make_df([100.0] * 5, highs=[100.0, 100.0, 105.0, 100.0, 100.0])
    res = run_backtest(df, sig(5, i0=BUY), take_profit_pct=0.04, fee_rate=FEE, stake=STAKE)
    t = res.trades[0]
    assert t.reason == "tp"
    assert t.exit_price == pytest.approx(104.0)
    assert t.pnl_usdt == pytest.approx(STAKE * (1 - FEE) * 1.04 * (1 - FEE) - STAKE)


def test_candle_touching_both_stop_and_tp_counts_as_stop():
    df = make_df([100.0] * 5, highs=[100.0, 100.0, 105.0, 100.0, 100.0],
                 lows=[100.0, 100.0, 97.0, 100.0, 100.0])
    res = run_backtest(df, sig(5, i0=BUY), stop_loss_pct=0.02, take_profit_pct=0.04,
                       fee_rate=FEE, stake=STAKE)
    assert res.trades[0].reason == "stop"


def test_sell_signal_ignored_when_exit_on_signal_is_off():
    df = make_df([100.0] * 6)
    res = run_backtest(df, sig(6, i0=BUY, i3=SELL), exit_on_signal=False,
                       fee_rate=FEE, stake=STAKE)
    assert [t.reason for t in res.trades] == ["end"]


def test_trend_filter_blocks_buys_below_ema_and_allows_them_above():
    # dug pad pa nagli skok: presek EMA nastaje dok je cena još ispod EMA(100)
    close = pd.Series(np.concatenate([np.linspace(200, 100, 150), np.linspace(100, 110, 20),
                                      np.linspace(110, 300, 80)]))
    plain = compute_signals(close, 5, 20)
    filtered = compute_signals(close, 5, 20, trend_period=100)
    first_plain = np.where(plain == BUY)[0][0]
    first_filtered = np.where(filtered == BUY)[0][0]
    assert first_filtered > first_plain
    ema100 = close.ewm(span=100, adjust=False).mean()
    assert close.iloc[first_filtered] > ema100.iloc[first_filtered]


def test_reenter_marks_every_candle_while_condition_holds():
    close = pd.Series(np.concatenate([np.linspace(100, 50, 60), np.linspace(50, 150, 60)]))
    edge = compute_signals(close, 5, 20)
    state = compute_signals(close, 5, 20, reenter=True)
    assert (edge == BUY).sum() == 1
    assert (state == BUY).sum() > 1
    assert (state[:20] == 0).all()
