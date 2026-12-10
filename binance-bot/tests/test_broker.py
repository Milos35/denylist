from decimal import Decimal

import pytest
import requests
from fakes import FakeClient, api_error, candles

from bot.broker import (AmbiguousOrder, DryRunBroker, LiveBroker, OrderRefused, Position,
                        ProtectionFailed, UnprotectedPosition)


def make():
    client = FakeClient("50000")
    return client, LiveBroker(client)


def make_pos():
    return Position("BTCUSDT", 50000.0, "0.00019", 9.5, 49000.0, 53000.0, "t", 1, 7, False)


def oco_call(client):
    return next(c for c in client.calls if isinstance(c, tuple) and c[0] == "oco")


# ----------------------------------------------------------- ulaz -----

def test_open_long_places_oco_with_rounded_prices_and_net_quantity():
    client, broker = make()
    pos = broker.open_long("BTCUSDT", 10.0, signal_candle=5)
    assert client.count("buy") == 1 and client.count("oco") == 1
    _, qty, tp, stop = oco_call(client)
    # 10/50000 = 0.0002 BTC, provizija u BTC 0.0000002 -> neto 0.0001998 -> korak 0.00001 -> 0.00019
    assert qty == Decimal("0.00019")
    assert tp == Decimal("53000.00") and stop == Decimal("49000.00")   # +6% / -2%
    assert pos.order_list_id == 7 and pos.qty == "0.00019" and pos.signal_candle == 5
    # trošak prodatog dela je srazmeran (prašina ostaje na računu i ne kvari P/L)
    assert pos.stake_usdt == pytest.approx(10.0 * 0.00019 / 0.0001998, rel=1e-6)


def test_below_minimum_notional_is_refused_without_any_order():
    client, broker = make()
    with pytest.raises(OrderRefused):
        broker.open_long("BTCUSDT", 3.0, signal_candle=1)
    assert client.count("buy") == 0


def test_exchange_rejection_is_never_retried():
    client, broker = make()
    client.buy_error = api_error(-2010, "insufficient balance")
    with pytest.raises(OrderRefused):
        broker.open_long("BTCUSDT", 10.0, signal_candle=1)
    assert client.count("buy") == 1 and client.count("oco") == 0


@pytest.mark.parametrize("error", [api_error(-1007, "timeout", 503), requests.Timeout("t")])
def test_ambiguous_buy_that_never_reached_exchange_is_not_resent(error):
    client, broker = make()
    client.buy_error = error            # a get_order po client id-ju vraća "ne postoji"
    with pytest.raises(OrderRefused):
        broker.open_long("BTCUSDT", 10.0, signal_candle=1)
    assert client.count("buy") == 1     # jedan jedini pokušaj slanja
    assert client.count("get_order") == 1


def test_ambiguous_buy_that_was_actually_filled_continues_to_protection_without_resending():
    client, broker = make()
    client.buy_error = requests.ConnectionError("reset")
    client.lookup_order = {"status": "FILLED", "executedQty": "0.00020", "cummulativeQuoteQty": "10.0"}
    pos = broker.open_long("BTCUSDT", 10.0, signal_candle=1)
    assert client.count("buy") == 1 and client.count("oco") == 1
    assert pos.order_list_id == 7


def test_ambiguous_buy_with_unclear_status_halts():
    client, broker = make()
    client.buy_error = api_error(-1007, "timeout", 503)
    client.lookup_order = {"status": "PARTIALLY_FILLED"}
    with pytest.raises(AmbiguousOrder):
        broker.open_long("BTCUSDT", 10.0, signal_candle=1)
    assert client.count("buy") == 1


def test_oco_failure_triggers_exactly_one_emergency_sell():
    client, broker = make()
    client.oco_error = api_error(-1013, "filter failure")
    with pytest.raises(ProtectionFailed) as err:
        broker.open_long("BTCUSDT", 10.0, signal_candle=1)
    assert client.count("oco") == 1 and client.count("sell") == 1
    assert err.value.exit.reason == "emergency"


def test_oco_and_emergency_sell_both_failing_halts_the_bot():
    client, broker = make()
    client.oco_error = api_error(-1013, "filter failure")
    client.sell_error = api_error(-2010, "insufficient balance")
    with pytest.raises(UnprotectedPosition):
        broker.open_long("BTCUSDT", 10.0, signal_candle=1)
    assert client.count("oco") == 1 and client.count("sell") == 1


# ------------------------------------------------- praćenje pozicije -----

def done_list(tp_status, stop_status):
    return {"listStatusType": "ALL_DONE", "orders": [{"orderId": 1}, {"orderId": 2}]}, {
        1: {"status": tp_status, "type": "LIMIT_MAKER", "executedQty": "0.00019",
            "cummulativeQuoteQty": "10.07"},
        2: {"status": stop_status, "type": "STOP_LOSS", "executedQty": "0.00019",
            "cummulativeQuoteQty": "9.31"},
    }


def test_active_oco_means_no_exit():
    client, broker = make()
    assert broker.check_position(make_pos()) is None


def test_take_profit_fill_is_detected():
    client, broker = make()
    client.order_list, client.legs = done_list("FILLED", "CANCELED")
    exit_ = broker.check_position(make_pos())
    assert exit_.reason == "tp"
    assert exit_.price == pytest.approx(53000.0)
    assert exit_.pnl_usdt == pytest.approx(10.07 * 0.999 - 9.5)


def test_stop_loss_fill_is_detected():
    client, broker = make()
    client.order_list, client.legs = done_list("CANCELED", "FILLED")
    exit_ = broker.check_position(make_pos())
    assert exit_.reason == "stop"
    assert exit_.pnl_usdt < 0


def test_oco_cancelled_by_hand_halts_as_unprotected():
    client, broker = make()
    client.order_list, client.legs = done_list("CANCELED", "CANCELED")
    with pytest.raises(UnprotectedPosition):
        broker.check_position(make_pos())


# ----------------------------------------------------- izlaz na signal -----

def test_signal_exit_cancels_oco_then_sells_once():
    client, broker = make()
    exit_ = broker.close_position(make_pos(), 50500.0)
    assert exit_.reason == "signal"
    names = [c if isinstance(c, str) else c[0] for c in client.calls]
    assert names.index("cancel") < names.index("sell") and client.count("sell") == 1
    assert client.calls[names.index("sell")][1] == Decimal("0.00019")


def test_signal_exit_race_when_oco_already_filled_does_not_sell_again():
    client, broker = make()
    client.cancel_error = api_error(-2011, "Unknown order sent")
    client.order_list, client.legs = done_list("FILLED", "CANCELED")
    exit_ = broker.close_position(make_pos())
    assert exit_.reason == "tp" and client.count("sell") == 0


def test_signal_exit_skipped_when_cancel_fails_but_oco_still_protects():
    client, broker = make()
    client.cancel_error = requests.Timeout("t")
    assert broker.close_position(make_pos()) is None
    assert client.count("sell") == 0


def test_sell_failing_after_oco_cancel_halts_instead_of_retrying():
    client, broker = make()
    client.sell_error = api_error(-1013, "filter")
    with pytest.raises(UnprotectedPosition):
        broker.close_position(make_pos())
    assert client.count("sell") == 1


# ------------------------------------------------------------ dry-run -----

def test_dry_run_broker_simulates_stop_and_take_profit_like_backtest():
    broker = DryRunBroker()
    pos = broker.open_long("BTCUSDT", 10.0, signal_candle=100, ref_price=50000.0)
    assert pos.stop_price == pytest.approx(49000) and pos.tp_price == pytest.approx(53000)
    assert pos.dry_run

    # svećica signala (open_time == 100) se ignoriše
    same = candles([50000.0], lows=[40000.0])
    same["open_time"] = 100
    assert broker.check_position(pos, same) is None

    later = candles([50000.0, 50000.0], lows=[50000.0, 48000.0])
    later["open_time"] = [101, 102]
    exit_ = broker.check_position(pos, later)
    assert exit_.reason == "stop" and exit_.price == pytest.approx(49000)
    assert exit_.pnl_usdt < 0


def test_dry_run_candle_touching_both_levels_counts_as_stop():
    broker = DryRunBroker()
    pos = broker.open_long("BTCUSDT", 10.0, signal_candle=0, ref_price=50000.0)
    c = candles([50000.0], lows=[48000.0])
    c["high"] = 60000.0
    c["open_time"] = 1
    assert broker.check_position(pos, c).reason == "stop"
