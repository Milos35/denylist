"""Režimi rada i zaštita: TESTNET je podrazumevan, pravi novac traži potvrdu."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import config

CONFIRM_PHRASE = "POTVRDJUJEM"


class SafetyError(RuntimeError):
    """Bot odbija da radi dok se uzrok ne reši (greška konfiguracije/stanja)."""


@dataclass(frozen=True)
class Mode:
    testnet: bool
    dry_run: bool

    @classmethod
    def from_config(cls) -> "Mode":
        return cls(testnet=not config.LIVE, dry_run=config.DRY_RUN)

    @property
    def name(self) -> str:
        if self.dry_run:
            return "dryrun"
        return "testnet" if self.testnet else "live"

    @property
    def label(self) -> str:
        return {
            "dryrun": "DRY_RUN (ništa se ne šalje, samo simulacija)",
            "testnet": "TESTNET (lažan novac)",
            "live": "LIVE (PRAVI NOVAC)",
        }[self.name]

    @property
    def state_path(self) -> Path:
        """Poseban state fajl po režimu, da se simulirane i prave pozicije ne mešaju."""
        base = Path(config.STATE_FILE)
        return base.with_name(f"{base.stem}.{self.name}{base.suffix}")


def mask_secret(secret: str | None) -> str:
    """Nikad ne prikazuje nijedan znak tajne, samo da li postoji."""
    return "(nije postavljeno)" if not secret else f"*** ({len(secret)} znakova)"


def load_credentials(env=None) -> tuple[str, str]:
    env = os.environ if env is None else env
    key = (env.get("BINANCE_API_KEY") or "").strip()
    secret = (env.get("BINANCE_API_SECRET") or "").strip()
    if not key or not secret:
        raise SafetyError("Nedostaju BINANCE_API_KEY i/ili BINANCE_API_SECRET u .env "
                          "(kopiraj .env.example u .env i popuni testnet ključeve).")
    return key, secret


def confirm_live(input_fn=input, print_fn=print) -> bool:
    """Traži da korisnik RUČNO ukuca tačno POTVRDJUJEM. Sve drugo (i EOF) je ne."""
    print_fn("=" * 60)
    print_fn("UPOZORENJE: LIVE režim trguje PRAVIM NOVCEM na Binance spot tržištu.")
    print_fn("Gubitak je moguć; backtest ne garantuje zaradu.")
    print_fn("=" * 60)
    try:
        answer = input_fn(f"Za nastavak ukucaj tačno {CONFIRM_PHRASE}: ")
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip() == CONFIRM_PHRASE


def resolve_mode(live: bool, dry_run: bool, input_fn=input, print_fn=print) -> Mode:
    """DRY_RUN nikad ne šalje naloge, pa mu potvrda ne treba. Za pravi LIVE treba."""
    if live and not dry_run:
        if not confirm_live(input_fn, print_fn):
            raise SafetyError("LIVE nije potvrđen. Vraćam se na bezbedan režim: ne pokrećem bota.")
        return Mode(testnet=False, dry_run=False)
    return Mode(testnet=not live, dry_run=dry_run)
