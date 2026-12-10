import numpy as np
import pandas as pd
import pytest
import requests
from fakes import FakeFeed, api_error, candles

from bot.broker import DryRunBroker, Position, UnprotectedPosition
from bot.risk import RiskManager
from bot.runner import Runner
from bot.safety import Mode, SafetyError
from bot.strategies.ema_cross import BUY, compute_signals

MODE = Mode(testnet=True, dry_run=True)


def buy_scenario():
    """Cene pa presek naviše; vraća zatvaranja do svećice sa BUY signalom."""
    closes = np.concatenate([np.linspace(100, 60, 80), np.linspace(60, 120, 80)])
    k = int(np.where(compute_signals(pd.Series(closes), 20, 50) == BUY)[0][0])
    return [float(x) for x in closes[:k + 1]]


def fresh_clock(df):
    return lambda: int(df["close_time"].iloc[-1]) / 1000 + 60


def make_runner(tmp_path, feed, now_fn, **kw):
    risk = RiskManager(tmp_path / "s.json", **kw.pop("risk_kw", {}))
    runner = Runner(DryRunBroker(), risk, feed, MODE, now_fn=now_fn,
                    sleep_fn=kw.pop("sleep_fn", lambda s: None), **kw)
    return runner, risk


def test_buy_signal_opens_exactly_one_position_and_candle_is_not_reprocessed(tmp_path):
    closes = buy_scenario()
    df = candles(closes)
    runner, risk = make_runner(tmp_path, FakeFeed(df), fresh_clock(df))
    runner.step()
    pos = risk.position("BTCUSDT")
    assert pos and pos["dry_run"] and pos["entry_price"] == pytest.approx(closes[-1])
    runner.step()                       # ista svećica: ništa novo
    assert len(risk.positions) == 1
    assert risk.last_candle("BTCUSDT") == int(df["open_time"].iloc[-1])


def test_stake_is_clamped_to_max_trade_amount(tmp_path):
    df = candles(buy_scenario())
    runner, risk = make_runner(tmp_path, FakeFeed(df), fresh_clock(df), stake=50.0)
    runner.step()
    assert risk.position("BTCUSDT")["stake_usdt"] == 10.0


def test_stop_loss_on_next_candle_closes_position_and_books_loss(tmp_path):
    closes = buy_scenario()
    df1 = candles(closes)
    feed = FakeFeed(df1)
    runner, risk = make_runner(tmp_path, feed, lambda: 10**12)
    runner.now = fresh_clock(df1)
    runner.step()
    assert risk.position("BTCUSDT")

    df2 = candles(closes + [closes[-1]], lows=closes + [closes[-1] * 0.97])
    feed.df = df2
    runner.now = fresh_clock(df2)
    runner.step()
    assert risk.position("BTCUSDT") is None
    assert risk.realized_pnl_today < 0


def test_daily_loss_limit_stops_new_entries(tmp_path):
    closes = buy_scenario()
    df1 = candles(closes)
    feed = FakeFeed(df1)
    runner, risk = make_runner(tmp_path, feed, fresh_clock(df1), risk_kw={"daily_loss_limit_usdt": 0.1})
    runner.step()
    df2 = candles(closes + [closes[-1]], lows=closes + [closes[-1] * 0.97])
    feed.df = df2
    runner.now = fresh_clock(df2)
    runner.step()
    assert risk.daily_limit_hit()
    assert not risk.can_open("BTCUSDT").ok


def test_stale_signal_is_ignored(tmp_path):
    df = candles(buy_scenario())
    stale = lambda: int(df["close_time"].iloc[-1]) / 1000 + 3600  # noqa: E731  (60 min > 15 min)
    runner, risk = make_runner(tmp_path, FakeFeed(df), stale)
    runner.step()
    assert risk.position("BTCUSDT") is None


def test_kill_switch_prevents_start(tmp_path):
    df = candles(buy_scenario())
    runner, risk = make_runner(tmp_path, FakeFeed(df), fresh_clock(df))
    risk.set_kill_switch("nezaštićena pozicija")
    with pytest.raises(SafetyError):
        runner.run(once=True)


def test_untracked_exchange_orders_prevent_start(tmp_path):
    df = candles(buy_scenario())
    runner, _ = make_runner(tmp_path, FakeFeed(df), fresh_clock(df))
    runner.broker.open_orders = lambda symbol: [{"orderId": 1}]
    with pytest.raises(SafetyError):
        runner.reconcile()


def test_position_from_another_mode_prevents_start(tmp_path):
    df = candles(buy_scenario())
    runner, risk = make_runner(tmp_path, FakeFeed(df), fresh_clock(df))
    risk.add_position("BTCUSDT", {"dry_run": False, "entry_price": 1, "stop_price": 1, "tp_price": 1})
    with pytest.raises(SafetyError):
        runner.reconcile()


def test_botahalt_sets_kill_switch_and_returns_code_2(tmp_path):
    df = candles(buy_scenario())
    runner, risk = make_runner(tmp_path, FakeFeed(df), fresh_clock(df))
    pos = DryRunBroker().open_long("BTCUSDT", 10.0, 0, 100.0)
    risk.add_position("BTCUSDT", pos.to_dict())

    def boom(position, new):
        raise UnprotectedPosition("OCO nestao")
    runner.broker.check_position = boom
    assert runner.run(once=True) == 2
    assert risk.kill_switch and "OCO nestao" in risk.kill_switch


def test_rate_limit_pauses_and_never_places_orders(tmp_path):
    sleeps = []
    runner, risk = make_runner(tmp_path, FakeFeed(error=api_error(-1003, "too many requests", 429)),
                               lambda: 0, sleep_fn=sleeps.append)
    assert runner.run(max_iterations=2) == 0
    assert sleeps and sleeps[0] >= 120
    assert not risk.positions


def test_connection_loss_backs_off_and_recovers(tmp_path):
    df = candles(buy_scenario())
    sleeps = []
    feed = FakeFeed(error=requests.ConnectionError("down"))
    runner, risk = make_runner(tmp_path, feed, fresh_clock(df), sleep_fn=sleeps.append)

    def recover(seconds):
        sleeps.append(seconds)
        feed.error, feed.df = None, df
    runner.sleep = recover
    assert runner.run(max_iterations=2) == 0
    assert sleeps[0] > 60                      # eksponencijalni backoff
    assert risk.position("BTCUSDT")            # posle oporavka radi normalno


def test_repeated_unexpected_errors_stop_the_bot(tmp_path):
    runner, _ = make_runner(tmp_path, FakeFeed(error=KeyError("x")), lambda: 0)
    assert runner.run(max_iterations=50) == 2
