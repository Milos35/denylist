"""Glavna petlja bota: svećice -> signal -> rizik -> broker.

Bezbednosna pravila petlje:
  * Svaka zatvorena svećica se obrađuje JEDNOM; označava se kao obrađena PRE
    slanja naloga, pa neuspeo nalog ne može da se ponovi u petlji.
  * Greške čitanja (veza, rate limit) se prolaze čekanjem; nalozi se ne ponavljaju.
  * Nepoznato/nezaštićeno stanje (BotHalt) pali kill-switch i zaustavlja bota.
"""
from __future__ import annotations

import logging
import time

import requests
from binance.exceptions import BinanceAPIException, BinanceRequestException

import config
from bot.broker import (BotHalt, OrderRefused, Position, ProtectionFailed)
from bot.safety import Mode, SafetyError
from bot.strategies.ema_cross import BUY, SELL, compute_signals

log = logging.getLogger("bot")
_CONFIG = object()  # "uzmi iz config.py" (None je smislena vrednost za trend filter)


class Runner:
    def __init__(self, broker, risk, feed, mode: Mode, *, symbols=None, interval=None,
                 fast=None, slow=None, trend_period=_CONFIG, exit_on_signal=None,
                 stake=None, now_fn=time.time, sleep_fn=time.sleep):
        self.broker, self.risk, self.feed, self.mode = broker, risk, feed, mode
        self.symbols = symbols or config.SYMBOLS
        self.interval = interval or config.INTERVAL
        self.fast = fast or config.EMA_FAST
        self.slow = slow or config.EMA_SLOW
        self.trend_period = config.TREND_FILTER_PERIOD if trend_period is _CONFIG else trend_period
        self.exit_on_signal = config.EXIT_ON_SIGNAL if exit_on_signal is None else exit_on_signal
        self.stake = stake if stake is not None else config.MAX_TRADE_USDT
        self.now = now_fn
        self.sleep = sleep_fn

    # --- start ----------------------------------------------------------------
    def reconcile(self) -> None:
        if self.risk.kill_switch:
            raise SafetyError(
                f"Kill-switch je aktivan: {self.risk.kill_switch}\nProveri stanje na berzi, pa "
                "pokreni `python main.py clear-halt` kad si sve rešio.")
        for symbol, pos in self.risk.positions.items():
            if bool(pos.get("dry_run")) != self.mode.dry_run:
                raise SafetyError(f"Pozicija {symbol} u {self.risk.path} je iz drugog režima rada.")
            log.info("Nastavljam praćenje pozicije %s (ulaz %.2f, SL %.2f, TP %.2f)", symbol,
                     pos["entry_price"], pos["stop_price"], pos["tp_price"])
        for symbol in self.symbols:
            if symbol not in self.risk.positions:
                untracked = self.broker.open_orders(symbol)
                if untracked:
                    raise SafetyError(
                        f"Na berzi postoji {len(untracked)} otvorenih naloga za {symbol} koje bot "
                        "ne prati. Otkaži ih (ili ih reši ručno), pa pokreni ponovo.")

    # --- jedan korak ------------------------------------------------------------
    def step(self) -> None:
        for symbol in self.symbols:
            self._step_symbol(symbol)

    def _step_symbol(self, symbol: str) -> None:
        df = self.feed.closed_candles(symbol, self.interval, config.KLINES_LIMIT)
        if df.empty:
            log.warning("Nema zatvorenih svećica za %s", symbol)
            return
        last_done = self.risk.last_candle(symbol)
        latest_open = int(df["open_time"].iloc[-1])
        new = df[df["open_time"] > last_done] if last_done is not None else df.iloc[-1:]

        # 1) izlaz po stop-lossu / take-profitu
        pos_dict = self.risk.position(symbol)
        if pos_dict:
            exit_ = self.broker.check_position(Position.from_dict(pos_dict), new)
            if exit_:
                self._record_exit(symbol, exit_)

        if new.empty:
            return

        # 2) svećica se troši PRE bilo kakvog naloga (nema ponavljanja u petlji)
        self.risk.set_last_candle(symbol, latest_open)
        signal = int(compute_signals(df["close"], self.fast, self.slow, self.trend_period)[-1])
        close = float(df["close"].iloc[-1])
        age_min = (self.now() - int(df["close_time"].iloc[-1]) / 1000) / 60
        log.info("ODLUKA %s svećica %s close=%.2f signal=%s pozicija=%s", symbol,
                 df.index[-1].strftime("%Y-%m-%d %H:%M"), close,
                 {BUY: "KUPI", SELL: "PRODAJ"}.get(signal, "nema"),
                 "da" if self.risk.position(symbol) else "ne")

        pos_dict = self.risk.position(symbol)
        if signal == SELL and pos_dict and self.exit_on_signal:
            exit_ = self.broker.close_position(Position.from_dict(pos_dict), close)
            if exit_:
                self._record_exit(symbol, exit_)
        elif signal == BUY and not pos_dict:
            self._open(symbol, latest_open, close, age_min)

    def _open(self, symbol: str, signal_candle: int, close: float, age_min: float) -> None:
        if age_min > config.MAX_SIGNAL_AGE_MIN:
            log.info("ODLUKA signal je zastareo (%.0f min) - preskačem ulaz", age_min)
            return
        decision = self.risk.can_open(symbol)
        if not decision.ok:
            log.info("ODLUKA ulaz preskočen: %s", decision.reason)
            return
        amount = self.risk.clamp_trade_amount(self.stake)
        try:
            pos = self.broker.open_long(symbol, amount, signal_candle, close)
        except OrderRefused as exc:
            log.error("NALOG nije izvršen: %s", exc)
            return
        except ProtectionFailed as exc:
            log.error("Pozicija zatvorena hitnom prodajom posle neuspelog OCO-a (%s). "
                      "P/L %.4f USDT.", exc, exc.exit.pnl_usdt)
            self.risk.record_pnl(exc.exit.pnl_usdt)
            return
        self.risk.add_position(symbol, pos.to_dict())
        log.info("POZICIJA otvorena %s | ulaz %.2f | stake %.2f USDT | SL %.2f | TP %.2f",
                 symbol, pos.entry_price, pos.stake_usdt, pos.stop_price, pos.tp_price)

    def _record_exit(self, symbol: str, exit_) -> None:
        self.risk.remove_position(symbol, exit_.pnl_usdt)
        log.info("IZLAZ %s razlog=%s cena=%.2f P/L=%+.4f USDT (približno, posle provizija) | "
                 "dnevni P/L %+.4f USDT", symbol, exit_.reason, exit_.price, exit_.pnl_usdt,
                 self.risk.realized_pnl_today)

    # --- petlja -----------------------------------------------------------------
    def run(self, once: bool = False, max_iterations: int | None = None) -> int:
        self.reconcile()
        log.info("START | režim: %s | %s %s | EMA %d/%d | SL %.1f%% TP %.1f%% | max %.0f USDT/trejd | "
                 "dnevni limit %.0f USDT | max %d pozicija", self.mode.label,
                 ",".join(self.symbols), self.interval, self.fast, self.slow,
                 config.STOP_LOSS_PCT * 100, config.TAKE_PROFIT_PCT * 100, self.stake,
                 config.DAILY_LOSS_LIMIT_USDT, config.MAX_OPEN_POSITIONS)
        errors = net_failures = iteration = 0
        while True:
            iteration += 1
            delay = config.POLL_SECONDS
            try:
                self.step()
                errors = net_failures = 0
            except KeyboardInterrupt:
                log.info("Zaustavljeno (Ctrl-C). Otvorene pozicije ostaju zaštićene OCO nalogom na berzi.")
                return 0
            except BotHalt as exc:
                return self._halt(str(exc), kill_switch=True)
            except BinanceAPIException as exc:
                if exc.code == -1003 or exc.status_code in (418, 429):
                    delay = self._retry_after(exc)
                    log.warning("RATE LIMIT (%s). Pauza %d s; nalozi se ne ponavljaju.", exc, delay)
                else:
                    errors += 1
                    log.error("Binance greška: %s", exc)
            except (requests.RequestException, BinanceRequestException, ConnectionError, TimeoutError) as exc:
                net_failures += 1
                delay = min(300, config.POLL_SECONDS * 2 ** min(net_failures, 4))
                log.warning("Prekid veze (%s). Probam ponovo za %d s (čitanje je bezbedno ponoviti).",
                            exc.__class__.__name__, delay)
            except Exception:  # noqa: BLE001
                errors += 1
                log.exception("Neočekivana greška")

            if errors >= config.MAX_CONSECUTIVE_ERRORS:
                return self._halt(f"{errors} uzastopnih neočekivanih grešaka", kill_switch=False)
            if once:
                return 0 if errors == 0 else 1
            if max_iterations is not None and iteration >= max_iterations:
                return 0
            self.sleep(delay)

    @staticmethod
    def _retry_after(exc: BinanceAPIException) -> int:
        default = 600 if exc.status_code == 418 else 120
        try:
            return min(3600, int(exc.response.headers.get("Retry-After", default)))
        except (AttributeError, ValueError, TypeError):
            return default

    def _halt(self, reason: str, kill_switch: bool) -> int:
        log.critical("BOT STAJE: %s", reason)
        if kill_switch:
            self.risk.set_kill_switch(reason)
            log.critical("Kill-switch je upisan u %s. Proveri nalog/pozicije na berzi, pa pokreni "
                         "`python main.py clear-halt`.", self.risk.path)
        return 2
