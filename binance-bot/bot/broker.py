"""Brokeri: LiveBroker (testnet/pravi Binance) i DryRunBroker (simulacija).

Pravila izvršavanja:
  * Svaki nalog je JEDAN pokušaj. Nikad nema automatskog ponavljanja slanja
    naloga (ni u petlji, ni posle greške).
  * Ako je ishod naloga nepoznat (timeout), proverava se po client id-ju (samo
    čitanje); ako ni to ne razjasni stanje, bot staje (BotHalt).
  * Posle kupovine odmah ide OCO (take-profit + stop-loss) na berzi. Ako OCO
    ne uspe, pokušava se JEDNA hitna prodaja; ako ni ona ne uspe, bot staje.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from decimal import Decimal

import requests
from binance.exceptions import BinanceAPIException, BinanceRequestException

import config
from bot.client import BinanceSpot, round_down, to_decimal

log = logging.getLogger("bot")

_AMBIGUOUS_CODES = {-1006, -1007}      # "status izvršenja nepoznat" / timeout pozadine
_TP_TYPES = {"LIMIT_MAKER", "LIMIT", "TAKE_PROFIT", "TAKE_PROFIT_LIMIT"}
_NOT_FILLED = {"CANCELED", "EXPIRED", "REJECTED", "EXPIRED_IN_MATCH"}


class BotHalt(RuntimeError):
    """Stanje je nepoznato ili nezaštićeno: bot staje i traži ljudsku proveru."""


class UnprotectedPosition(BotHalt):
    pass


class AmbiguousOrder(BotHalt):
    pass


class OrderRefused(RuntimeError):
    """Nalog sigurno NIJE postavljen (odbijen ili nije stigao do berze)."""


class ProtectionFailed(RuntimeError):
    """OCO nije uspeo, ali je hitna prodaja zatvorila poziciju (nosi izlaz)."""

    def __init__(self, exit_: "Exit", message: str):
        super().__init__(message)
        self.exit = exit_


@dataclass
class Position:
    symbol: str
    entry_price: float
    qty: str                 # string da se ne gubi preciznost u JSON-u
    stake_usdt: float
    stop_price: float
    tp_price: float
    opened_at: str
    signal_candle: int       # open_time svećice čiji je signal otvorio poziciju
    order_list_id: int | None = None
    dry_run: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Position":
        return cls(**d)


@dataclass
class Exit:
    reason: str              # "stop" | "tp" | "signal" | "emergency"
    price: float
    pnl_usdt: float          # približno, posle procenjenih provizija


def _is_ambiguous(exc: Exception) -> bool:
    if isinstance(exc, BinanceAPIException):
        return exc.code in _AMBIGUOUS_CODES or (exc.status_code or 0) >= 500
    return isinstance(exc, (requests.RequestException, BinanceRequestException,
                            TimeoutError, ConnectionError))


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class LiveBroker:
    dry_run = False

    def __init__(self, client: BinanceSpot, fee_rate: float = config.FEE_RATE):
        self.client = client
        self.fee_rate = fee_rate

    # --- pomoćno --------------------------------------------------------------
    @staticmethod
    def _new_id(prefix: str) -> str:
        return f"{prefix}-{uuid.uuid4().hex[:20]}"

    def _net_quote(self, order: dict, quote_asset: str) -> Decimal:
        """Primljeni USDT posle provizije (iz fills ako postoji, inače procena)."""
        quote = to_decimal(order.get("cummulativeQuoteQty", "0"))
        fills = order.get("fills") or []
        fee_quote = [to_decimal(f["commission"]) for f in fills
                     if f.get("commissionAsset") == quote_asset]
        if fee_quote:
            return quote - sum(fee_quote, Decimal(0))
        return quote * (1 - to_decimal(self.fee_rate))

    def open_orders(self, symbol: str) -> list:
        return self.client.open_orders(symbol)

    # --- ulaz -----------------------------------------------------------------
    def open_long(self, symbol: str, quote_usdt: float, signal_candle: int,
                  ref_price: float | None = None) -> Position:
        rules = self.client.symbol_rules(symbol)
        if to_decimal(quote_usdt) < rules.min_notional:
            raise OrderRefused(f"{quote_usdt} USDT je ispod minimalnog iznosa naloga "
                               f"({rules.min_notional} USDT) za {symbol}")

        buy_id = self._new_id("buy")
        log.info("NALOG kupovina (market) %s za %.2f USDT [id=%s]", symbol, quote_usdt, buy_id)
        try:
            resp = self.client.market_buy_quote(symbol, quote_usdt, buy_id)
        except Exception as exc:  # noqa: BLE001 - klasifikujemo ispod
            resp = self._resolve_failed_buy(symbol, buy_id, exc)

        executed = to_decimal(resp.get("executedQty", "0"))
        quote_spent = to_decimal(resp.get("cummulativeQuoteQty", "0"))
        if resp.get("status") != "FILLED" or executed <= 0:
            raise AmbiguousOrder(f"Market kupovina nije FILLED (status={resp.get('status')}); "
                                 "proveri stanje na berzi.")
        entry = quote_spent / executed
        fills = resp.get("fills")
        if fills is not None:
            fee_base = sum((to_decimal(f["commission"]) for f in fills
                            if f.get("commissionAsset") == rules.base_asset), Decimal(0))
        else:
            fee_base = executed * to_decimal(self.fee_rate)
        net_qty = executed - fee_base
        sell_qty = round_down(net_qty, rules.step_size)
        log.info("KUPLJENO %s qty=%s ulazna cena=%.2f potrošeno=%.4f USDT",
                 symbol, executed, entry, quote_spent)
        if sell_qty < rules.min_qty:
            raise UnprotectedPosition(f"Kupljena količina {sell_qty} je ispod minimuma za prodaju; "
                                      "pozicija nije zaštićena. Proveri ručno.")
        # Zaokruživanje na korak lota ostavlja malo "prašine" na računu. Trošak se
        # računa srazmerno PRODATOM delu, da P/L ne bude lažno loš zbog te prašine.
        stake = float(quote_spent * sell_qty / net_qty)

        stop = round_down(entry * (1 - to_decimal(config.STOP_LOSS_PCT)), rules.tick_size)
        tp = round_down(entry * (1 + to_decimal(config.TAKE_PROFIT_PCT)), rules.tick_size)
        oco_id = self._protect(symbol, sell_qty, tp, stop, stake, rules.quote_asset)
        log.info("OCO postavljen %s | take-profit=%s stop-loss=%s qty=%s [orderListId=%s]",
                 symbol, tp, stop, sell_qty, oco_id)
        return Position(symbol=symbol, entry_price=float(entry), qty=str(sell_qty),
                        stake_usdt=stake, stop_price=float(stop), tp_price=float(tp),
                        opened_at=_now_iso(), signal_candle=signal_candle,
                        order_list_id=oco_id, dry_run=False)

    def _resolve_failed_buy(self, symbol: str, buy_id: str, exc: Exception) -> dict:
        if not _is_ambiguous(exc):
            raise OrderRefused(f"Binance je odbio kupovinu: {exc}") from exc
        log.warning("Ishod kupovine nepoznat (%s). Proveravam po client id-ju; NE šaljem ponovo.", exc)
        try:
            order = self.client.get_order(symbol, client_order_id=buy_id)
        except BinanceAPIException as lookup:
            if lookup.code == -2013:  # nalog ne postoji
                raise OrderRefused("Kupovina nije stigla do berze (nalog ne postoji).") from exc
            raise AmbiguousOrder(f"Ne mogu da utvrdim ishod kupovine: {lookup}") from lookup
        except Exception as lookup:  # noqa: BLE001
            raise AmbiguousOrder(f"Ne mogu da utvrdim ishod kupovine: {lookup}") from lookup
        status = order.get("status")
        if status == "FILLED":
            return order
        if status in _NOT_FILLED:
            raise OrderRefused(f"Kupovina nije izvršena (status {status}).")
        raise AmbiguousOrder(f"Kupovina u nejasnom statusu {status}; proveri berzu.")

    def _protect(self, symbol, qty, tp, stop, stake, quote_asset) -> int:
        oco_id = self._new_id("oco")
        try:
            resp = self.client.place_oco_sell(symbol, qty, tp, stop, oco_id)
            return int(resp["orderListId"])
        except Exception as exc:  # noqa: BLE001
            if _is_ambiguous(exc):
                try:
                    found = self.client.get_order_list(client_list_id=oco_id)
                    if found.get("listStatusType") == "EXEC_STARTED":
                        return int(found["orderListId"])
                except Exception:  # noqa: BLE001
                    pass
            log.critical("OCO nije postavljen (%s): pozicija je BEZ ZAŠTITE. "
                         "Jedan pokušaj hitne prodaje.", exc)
            raise ProtectionFailed(self._emergency_sell(symbol, qty, stake, quote_asset),
                                   str(exc)) from exc

    def _emergency_sell(self, symbol, qty, stake, quote_asset) -> Exit:
        sell_id = self._new_id("emg")
        try:
            resp = self.client.market_sell(symbol, qty, sell_id)
        except Exception as exc:  # noqa: BLE001
            raise UnprotectedPosition(
                f"Hitna prodaja nije uspela ({exc}). Pozicija {symbol} je NEZAŠTIĆENA - "
                "reši je ručno na berzi.") from exc
        return self._exit_from_market(resp, stake, quote_asset, "emergency")

    def _exit_from_market(self, resp: dict, stake: float, quote_asset: str, reason: str) -> Exit:
        executed = to_decimal(resp.get("executedQty", "0"))
        if executed <= 0:
            raise UnprotectedPosition("Market prodaja nije izvršena; proveri stanje na berzi.")
        price = float(to_decimal(resp["cummulativeQuoteQty"]) / executed)
        pnl = float(self._net_quote(resp, quote_asset)) - stake
        return Exit(reason, price, pnl)

    # --- praćenje i izlaz -------------------------------------------------------
    def check_position(self, pos: Position, new_candles=None) -> Exit | None:
        order_list = self.client.get_order_list(order_list_id=pos.order_list_id)
        return self._exit_from_order_list(pos, order_list)

    def _exit_from_order_list(self, pos: Position, order_list: dict) -> Exit | None:
        status = order_list.get("listStatusType")
        if status == "EXEC_STARTED":
            return None
        if status != "ALL_DONE":
            raise UnprotectedPosition(f"OCO {pos.order_list_id} je u neočekivanom statusu "
                                      f"{status}. Proveri berzu.")
        legs = [self.client.get_order(pos.symbol, order_id=o["orderId"])
                for o in order_list.get("orders", [])]
        filled = [o for o in legs if o.get("status") == "FILLED"]
        if not filled:
            raise UnprotectedPosition(f"OCO {pos.order_list_id} je završen bez izvršenja "
                                      "(otkazan ručno?). Pozicija je NEZAŠTIĆENA.")
        leg = filled[0]
        quote_asset = self.client.symbol_rules(pos.symbol).quote_asset
        executed = to_decimal(leg["executedQty"])
        price = float(to_decimal(leg["cummulativeQuoteQty"]) / executed)
        pnl = float(self._net_quote(leg, quote_asset)) - pos.stake_usdt
        return Exit("tp" if leg.get("type") in _TP_TYPES else "stop", price, pnl)

    def close_position(self, pos: Position, ref_price: float | None = None) -> Exit | None:
        """Izlaz na signal: otkaži OCO pa market prodaja (po jedan pokušaj)."""
        try:
            self.client.cancel_oco(pos.symbol, pos.order_list_id)
        except Exception as exc:  # noqa: BLE001
            log.warning("Otkazivanje OCO nije uspelo (%s). Proveravam stvarno stanje.", exc)
            order_list = self.client.get_order_list(order_list_id=pos.order_list_id)
            exit_ = self._exit_from_order_list(pos, order_list)
            if exit_ is None:
                log.warning("OCO je i dalje aktivan (pozicija zaštićena); izlaz na signal preskočen.")
            return exit_

        quote_asset = self.client.symbol_rules(pos.symbol).quote_asset
        sell_id = self._new_id("sig")
        log.info("NALOG prodaja (market, izlaz na signal) %s qty=%s [id=%s]", pos.symbol, pos.qty, sell_id)
        try:
            resp = self.client.market_sell(pos.symbol, Decimal(pos.qty), sell_id)
        except Exception as exc:  # noqa: BLE001
            raise UnprotectedPosition(
                f"OCO je otkazan, ali prodaja nije uspela ({exc}). Pozicija {pos.symbol} je "
                "NEZAŠTIĆENA - reši je ručno na berzi.") from exc
        return self._exit_from_market(resp, pos.stake_usdt, quote_asset, "signal")


class DryRunBroker:
    """Simulacija: ništa se ne šalje berzi. Izlaze računa po OHLC novih svećica."""
    dry_run = True

    def __init__(self, fee_rate: float = config.FEE_RATE):
        self.fee_rate = fee_rate

    def open_orders(self, symbol: str) -> list:
        return []

    def open_long(self, symbol: str, quote_usdt: float, signal_candle: int,
                  ref_price: float | None = None) -> Position:
        entry = float(ref_price)
        qty = quote_usdt * (1 - self.fee_rate) / entry
        pos = Position(symbol=symbol, entry_price=entry, qty=repr(qty), stake_usdt=quote_usdt,
                       stop_price=entry * (1 - config.STOP_LOSS_PCT),
                       tp_price=entry * (1 + config.TAKE_PROFIT_PCT),
                       opened_at=_now_iso(), signal_candle=signal_candle,
                       order_list_id=None, dry_run=True)
        log.info("DRY_RUN bi kupio %s za %.2f USDT @ ~%.2f | bi postavio OCO: take-profit=%.2f "
                 "stop-loss=%.2f", symbol, quote_usdt, entry, pos.tp_price, pos.stop_price)
        return pos

    def check_position(self, pos: Position, new_candles=None) -> Exit | None:
        if new_candles is None or len(new_candles) == 0:
            return None
        qty = float(pos.qty)
        for row in new_candles.itertuples():
            if int(row.open_time) <= pos.signal_candle:
                continue
            if row.low <= pos.stop_price:       # i stop i TP u istoj sveći -> važi stop
                price, reason = min(row.open, pos.stop_price), "stop"
            elif row.high >= pos.tp_price:
                price, reason = pos.tp_price, "tp"
            else:
                continue
            return Exit(reason, price, qty * price * (1 - self.fee_rate) - pos.stake_usdt)
        return None

    def close_position(self, pos: Position, ref_price: float | None = None) -> Exit | None:
        price = float(ref_price)
        log.info("DRY_RUN bi prodao %s qty=%s @ ~%.2f (izlaz na signal)", pos.symbol, pos.qty, price)
        return Exit("signal", price, float(pos.qty) * price * (1 - self.fee_rate) - pos.stake_usdt)
