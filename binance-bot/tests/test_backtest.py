import numpy as np
import pandas as pd
import pytest

from bot import data
from bot.backtest import max_drawdown, run_backtest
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


def signals(n, **at):
    s = np.zeros(n, dtype=np.int8)
    for i, v in at.items():
        s[int(i[1:])] = v
    return s


def test_round_trip_costs_two_fees():
    df = make_df([100.0] * 6)
    res = run_backtest(df, signals(6, i0=BUY, i3=SELL), fee_rate=FEE, stake=STAKE)
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.reason == "signal"
    assert t.entry_time == df.index[1] and t.exit_time == df.index[4]
    assert t.pnl_usdt == pytest.approx(STAKE * (1 - FEE) ** 2 - STAKE, abs=1e-9)


def test_no_lookahead_entry_uses_next_open_not_signal_close():
    df = make_df([100.0] * 5, closes=[105.0, 100.0, 100.0, 100.0, 100.0])
    res = run_backtest(df, signals(5, i0=BUY), fee_rate=FEE, stake=STAKE)
    assert res.trades[0].entry_price == 100.0  # ne 105 (zatvaranje signalne sveće)


def test_stop_loss_fills_at_stop_price():
    df = make_df([100.0] * 5, lows=[100.0, 100.0, 97.0, 100.0, 100.0])
    res = run_backtest(df, signals(5, i0=BUY), fee_rate=FEE, stop_loss_pct=0.02, stake=STAKE)
    t = res.trades[0]
    assert t.reason == "stop"
    assert t.exit_price == pytest.approx(98.0)
    assert t.pnl_usdt == pytest.approx(STAKE * (1 - FEE) * 0.98 * (1 - FEE) - STAKE)


def test_gap_below_stop_fills_at_open():
    df = make_df([100.0, 100.0, 90.0, 90.0, 90.0], lows=[100.0, 100.0, 89.0, 90.0, 90.0])
    res = run_backtest(df, signals(5, i0=BUY), fee_rate=FEE, stop_loss_pct=0.02, stake=STAKE)
    t = res.trades[0]
    assert t.reason == "stop"
    assert t.exit_price == pytest.approx(90.0)  # ne 98: gap je preskočio stop


def test_slippage_makes_result_worse():
    df = make_df([100.0] * 6)
    sig = signals(6, i0=BUY, i3=SELL)
    base = run_backtest(df, sig, fee_rate=FEE, stake=STAKE).trades[0].pnl_usdt
    slipped = run_backtest(df, sig, fee_rate=FEE, slippage=0.0005, stake=STAKE).trades[0].pnl_usdt
    assert slipped < base


def test_open_position_is_closed_at_end_of_data():
    df = make_df([100.0] * 5)
    res = run_backtest(df, signals(5, i0=BUY), fee_rate=FEE, stake=STAKE)
    assert [t.reason for t in res.trades] == ["end"]


def test_max_drawdown():
    dd_usdt, dd_pct = max_drawdown(np.array([10.0, 12.0, 9.0, 11.0]))
    assert dd_usdt == pytest.approx(3.0)
    assert dd_pct == pytest.approx(0.25)


def test_signals_cross_up_and_down_once_each_and_warmup_is_silent():
    close = pd.Series(np.concatenate([
        np.linspace(100, 50, 100), np.linspace(50, 150, 100), np.linspace(150, 20, 100)]))
    sig = compute_signals(close, 5, 20)
    assert (sig[:20] == 0).all()
    ups, downs = np.where(sig == BUY)[0], np.where(sig == SELL)[0]
    assert len(ups) == 1 and len(downs) == 1
    assert 100 <= ups[0] < downs[0]


def test_resample_keeps_only_complete_groups():
    opens = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    df = make_df([float(x) for x in opens],
                 highs=[float(x) + 0.5 for x in opens],
                 lows=[float(x) - 0.5 for x in opens],
                 closes=[float(x) + 0.1 for x in opens])
    out = data.resample_ohlc(df, "4h")
    assert len(out) == 2  # deveta svećica je nepotpuna grupa -> odbačena
    first = out.iloc[0]
    assert first["open"] == 1.0 and first["close"] == pytest.approx(4.1)
    assert first["high"] == pytest.approx(4.5) and first["low"] == pytest.approx(0.5)
