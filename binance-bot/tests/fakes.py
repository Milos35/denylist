"""Lažni delovi za testove (bez mreže i bez ključeva)."""
from decimal import ROUND_DOWN, Decimal

import pandas as pd
from binance.exceptions import BinanceAPIException

from bot.client import SymbolRules

H4_MS = 4 * 3600 * 1000

RULES = SymbolRules(symbol="BTCUSDT", base_asset="BTC", quote_asset="USDT",
                    tick_size=Decimal("0.01"), step_size=Decimal("0.00001"),
                    min_qty=Decimal("0.00001"), min_notional=Decimal("5"))


def api_error(code, msg="greska", status=400):
    return BinanceAPIException(None, status, f'{{"code": {code}, "msg": "{msg}"}}')


class FakeClient:
    """Lažni BinanceSpot: beleži svaki poziv i vraća unapred zadate odgovore."""

    def __init__(self, price="50000"):
        self.calls = []
        self.price = Decimal(price)
        self.buy_error = self.oco_error = self.sell_error = self.cancel_error = None
        self.lookup_order = None           # odgovor za get_order po client id-ju
        self.order_list = {"listStatusType": "EXEC_STARTED", "orderListId": 7, "orders": []}
        self.legs = {}                     # orderId -> order
        self.open = []

    def count(self, name):
        return sum(1 for c in self.calls if (c if isinstance(c, str) else c[0]) == name)

    def symbol_rules(self, symbol):
        return RULES

    def open_orders(self, symbol):
        return self.open

    def market_buy_quote(self, symbol, quote_usdt, client_order_id):
        self.calls.append("buy")
        if self.buy_error:
            raise self.buy_error
        qty = (Decimal(str(quote_usdt)) / self.price).quantize(Decimal("0.00001"), rounding=ROUND_DOWN)
        return {"status": "FILLED", "executedQty": str(qty),
                "cummulativeQuoteQty": str(qty * self.price),
                "fills": [{"commission": str(qty * Decimal("0.001")), "commissionAsset": "BTC"}]}

    def place_oco_sell(self, symbol, quantity, take_profit_price, stop_price, list_client_id):
        self.calls.append(("oco", quantity, take_profit_price, stop_price))
        if self.oco_error:
            raise self.oco_error
        return {"orderListId": 7}

    def market_sell(self, symbol, quantity, client_order_id):
        self.calls.append(("sell", quantity))
        if self.sell_error:
            raise self.sell_error
        quote = Decimal(str(quantity)) * self.price
        return {"status": "FILLED", "executedQty": str(quantity), "cummulativeQuoteQty": str(quote),
                "fills": [{"commission": str(quote * Decimal("0.001")), "commissionAsset": "USDT"}]}

    def get_order(self, symbol, order_id=None, client_order_id=None):
        self.calls.append("get_order")
        if order_id is not None:
            return self.legs[order_id]
        if self.lookup_order is None:
            raise api_error(-2013, "Order does not exist")
        return self.lookup_order

    def get_order_list(self, order_list_id=None, client_list_id=None):
        self.calls.append("get_order_list")
        return self.order_list

    def cancel_oco(self, symbol, order_list_id):
        self.calls.append("cancel")
        if self.cancel_error:
            raise self.cancel_error
        return {}


class FakeFeed:
    def __init__(self, df=None, error=None):
        self.df, self.error = df, error

    def closed_candles(self, symbol, interval, limit):
        if self.error:
            raise self.error
        return self.df


def candles(closes, lows=None):
    """Ravne 4h svećice (open=high=close) osim opcionih `lows`."""
    n = len(closes)
    open_time = [i * H4_MS for i in range(n)]
    df = pd.DataFrame({
        "open_time": open_time, "open": closes, "high": closes,
        "low": lows if lows is not None else closes, "close": closes, "volume": 1.0,
        "close_time": [t + H4_MS - 1 for t in open_time],
    })
    df.index = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    return df
