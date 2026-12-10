"""Tanak wrapper oko python-binance: SAMO ono što bot sme da radi na spot tržištu.

Namerno NEMA: withdraw, transfer, margin, futures, pozajmice... Ostatak koda
nikad ne dobija sirovi Client, pa takve pozive ne može ni da napravi
(proverava ga tests/test_client_surface.py).
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_DOWN, Decimal


def to_decimal(x) -> Decimal:
    return x if isinstance(x, Decimal) else Decimal(str(x))


def round_down(value, step) -> Decimal:
    """Zaokružuje naniže na umnožak `step` (tick/step size berze)."""
    value, step = to_decimal(value), to_decimal(step)
    return (value / step).to_integral_value(rounding=ROUND_DOWN) * step


def fmt(value) -> str:
    """Decimal -> običan string bez eksponenta (Binance ne prihvata 1E-5)."""
    return format(to_decimal(value).normalize(), "f")


@dataclass(frozen=True)
class SymbolRules:
    symbol: str
    base_asset: str
    quote_asset: str
    tick_size: Decimal
    step_size: Decimal
    min_qty: Decimal
    min_notional: Decimal


class BinanceSpot:
    def __init__(self, api_key: str, api_secret: str, testnet: bool, client=None):
        if client is None:
            from binance.client import Client
            client = Client(api_key, api_secret, testnet=testnet,
                            requests_params={"timeout": 20})
        self._c = client
        self._rules: dict[str, SymbolRules] = {}

    # --- čitanje --------------------------------------------------------------
    def symbol_rules(self, symbol: str) -> SymbolRules:
        if symbol not in self._rules:
            info = self._c.get_symbol_info(symbol)
            if not info:
                raise ValueError(f"Nepoznat simbol {symbol}")
            if info.get("status") != "TRADING":
                raise ValueError(f"{symbol} nije u statusu TRADING ({info.get('status')})")
            f = {x["filterType"]: x for x in info["filters"]}
            notional = f.get("NOTIONAL") or f.get("MIN_NOTIONAL") or {}
            self._rules[symbol] = SymbolRules(
                symbol=symbol,
                base_asset=info["baseAsset"],
                quote_asset=info["quoteAsset"],
                tick_size=Decimal(f["PRICE_FILTER"]["tickSize"]),
                step_size=Decimal(f["LOT_SIZE"]["stepSize"]),
                min_qty=Decimal(f["LOT_SIZE"]["minQty"]),
                min_notional=Decimal(str(notional.get("minNotional", "5"))),
            )
        return self._rules[symbol]

    def get_order(self, symbol: str, order_id: int | None = None,
                  client_order_id: str | None = None) -> dict:
        if order_id is not None:
            return self._c.get_order(symbol=symbol, orderId=order_id)
        return self._c.get_order(symbol=symbol, origClientOrderId=client_order_id)

    def get_order_list(self, order_list_id: int | None = None,
                       client_list_id: str | None = None) -> dict:
        if order_list_id is not None:
            return self._c.v3_get_order_list(orderListId=order_list_id)
        return self._c.v3_get_order_list(origClientOrderId=client_list_id)

    def open_orders(self, symbol: str) -> list:
        return self._c.get_open_orders(symbol=symbol)

    # --- nalozi (svaki je JEDAN pokušaj; ponavljanje odlučuje pozivalac, nikad petlja) ---
    def market_buy_quote(self, symbol: str, quote_usdt: float, client_order_id: str) -> dict:
        return self._c.create_order(
            symbol=symbol, side="BUY", type="MARKET",
            quoteOrderQty=f"{quote_usdt:.2f}", newClientOrderId=client_order_id,
            newOrderRespType="FULL")

    def market_sell(self, symbol: str, quantity, client_order_id: str) -> dict:
        return self._c.create_order(
            symbol=symbol, side="SELL", type="MARKET",
            quantity=fmt(quantity), newClientOrderId=client_order_id,
            newOrderRespType="FULL")

    def place_oco_sell(self, symbol: str, quantity, take_profit_price, stop_price,
                       list_client_id: str) -> dict:
        """OCO prodaja: LIMIT_MAKER (take-profit) iznad + STOP_LOSS (market) ispod.

        Stop je market, a ne stop-limit, jer stop-limit može da ostane neizvršen
        kad cena brzo prođe kroz limit - pozicija bi ostala nezaštićena.
        """
        return self._c.create_oco_order(
            symbol=symbol, side="SELL", quantity=fmt(quantity),
            aboveType="LIMIT_MAKER", abovePrice=fmt(take_profit_price),
            belowType="STOP_LOSS", belowStopPrice=fmt(stop_price),
            listClientOrderId=list_client_id, newOrderRespType="FULL")

    def cancel_oco(self, symbol: str, order_list_id: int) -> dict:
        return self._c.v3_delete_order_list(symbol=symbol, orderListId=order_list_id)
