"""Upravljanje rizikom i trajno stanje bota (state.<režim>.json).

Čuva: otvorene pozicije, dnevni realizovani P/L, poslednju obrađenu svećicu i
kill-switch. Stanje je trajno, pa restart bota NE resetuje dnevni limit.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import config
from bot.safety import SafetyError

log = logging.getLogger("bot")


@dataclass
class Decision:
    ok: bool
    reason: str = ""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class RiskManager:
    def __init__(self, state_path, now_fn=_utc_now, max_trade_usdt: float | None = None,
                 daily_loss_limit_usdt: float | None = None, max_positions: int | None = None):
        self.path = Path(state_path)
        self._now = now_fn
        self.max_trade = config.MAX_TRADE_USDT if max_trade_usdt is None else max_trade_usdt
        self.daily_limit = (config.DAILY_LOSS_LIMIT_USDT if daily_loss_limit_usdt is None
                            else daily_loss_limit_usdt)
        self.max_positions = (config.MAX_OPEN_POSITIONS if max_positions is None
                              else max_positions)
        self.state = self._load()
        self._roll_day()

    # --- stanje ---------------------------------------------------------------
    def _load(self) -> dict:
        default = {"version": 1, "day": None, "realized_pnl_today": 0.0,
                   "positions": {}, "last_candle": {}, "kill_switch": None}
        if not self.path.exists():
            return default
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            # Ne resetujemo tiho: to bi obrisalo dnevni limit i evidenciju pozicija.
            raise SafetyError(f"{self.path} je oštećen ({exc}). Proveri pozicije na berzi, "
                              "pa ga ručno ispravi ili obriši.") from exc
        default.update(loaded)
        return default

    def _save(self) -> None:
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.state, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.path)  # atomično: nema polovičnog fajla posle pada

    def _today(self) -> str:
        return self._now().astimezone(timezone.utc).date().isoformat()

    def _roll_day(self) -> None:
        today = self._today()
        if self.state.get("day") != today:
            self.state["day"] = today
            self.state["realized_pnl_today"] = 0.0
            self._save()

    # --- upiti ----------------------------------------------------------------
    @property
    def positions(self) -> dict:
        return self.state["positions"]

    def position(self, symbol: str) -> dict | None:
        return self.positions.get(symbol)

    def last_candle(self, symbol: str) -> int | None:
        return self.state["last_candle"].get(symbol)

    @property
    def kill_switch(self) -> str | None:
        return self.state.get("kill_switch")

    @property
    def realized_pnl_today(self) -> float:
        self._roll_day()
        return float(self.state["realized_pnl_today"])

    def daily_limit_hit(self) -> bool:
        return self.realized_pnl_today <= -self.daily_limit

    def clamp_trade_amount(self, requested: float | None = None) -> float:
        """Iznos po trejdu nikad ne prelazi MAX_TRADE_USDT."""
        return round(min(self.max_trade, requested if requested is not None else self.max_trade), 2)

    def can_open(self, symbol: str) -> Decision:
        self._roll_day()
        if self.kill_switch:
            return Decision(False, f"kill-switch aktivan: {self.kill_switch}")
        if self.daily_limit_hit():
            return Decision(False, f"dnevni limit gubitka dostignut ({self.realized_pnl_today:.2f} "
                                   f"USDT); nema novih ulaza do sutra (UTC)")
        if symbol in self.positions:
            return Decision(False, f"već postoji otvorena pozicija na {symbol}")
        if len(self.positions) >= self.max_positions:
            return Decision(False, f"dostignut maksimum od {self.max_positions} otvorenih pozicija")
        return Decision(True)

    # --- izmene ---------------------------------------------------------------
    def add_position(self, symbol: str, position: dict) -> None:
        self.state["positions"][symbol] = position
        self._save()

    def remove_position(self, symbol: str, pnl_usdt: float) -> None:
        self.state["positions"].pop(symbol, None)
        self.record_pnl(pnl_usdt)

    def record_pnl(self, pnl_usdt: float) -> None:
        self._roll_day()
        self.state["realized_pnl_today"] = round(float(self.state["realized_pnl_today"]) + pnl_usdt, 8)
        self._save()
        if self.daily_limit_hit():
            log.warning("DNEVNI LIMIT GUBITKA dostignut (%.2f USDT, limit %.2f). Nema novih ulaza "
                        "do sutra (UTC); postojeće pozicije ostaju zaštićene OCO nalogom.",
                        self.realized_pnl_today, self.daily_limit)

    def set_last_candle(self, symbol: str, open_time_ms: int) -> None:
        self.state["last_candle"][symbol] = int(open_time_ms)
        self._save()

    def set_kill_switch(self, reason: str) -> None:
        self.state["kill_switch"] = reason
        self._save()

    def clear_kill_switch(self) -> None:
        self.state["kill_switch"] = None
        self._save()
