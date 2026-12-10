"""Centralna konfiguracija bota.

Sve sigurnosne granice su ovde, na jednom mestu. API ključevi NIKAD ne idu
ovde - samo u .env (BINANCE_API_KEY / BINANCE_API_SECRET).
"""
import os

from dotenv import load_dotenv

load_dotenv()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


# --- Režim rada --------------------------------------------------------------
# Podrazumevano: TESTNET + DRY_RUN. Pravi novac samo ako je LIVE=true u .env
# i ako korisnik ručno ukuca "POTVRDJUJEM" u terminalu (proverava bot/safety.py).
LIVE = _env_bool("LIVE", False)
DRY_RUN = _env_bool("DRY_RUN", True)  # True: samo ispisuje šta bi uradio
TESTNET = not LIVE

# --- Zaštita od gubitka (obavezna) -------------------------------------------
MAX_TRADE_USDT = 10.0          # maksimalan iznos po trejdu
STOP_LOSS_PCT = 0.02           # stop-loss 2% ispod ulazne cene
DAILY_LOSS_LIMIT_USDT = 5.0    # kad se dostigne, bot staje do sutradan (UTC)
MAX_OPEN_POSITIONS = 3         # najviše istovremeno otvorenih pozicija
FEE_RATE = 0.001               # 0.1% provizija po strani (koristi backtest)

# Samo spot. Nema leverage-a, futures-a, margin-a, withdraw-a ni transfera.

# --- Tržište i strategija (EMA crossover) ------------------------------------
SYMBOLS = ["BTCUSDT"]
INTERVAL = "1h"
EMA_FAST = 20
EMA_SLOW = 50

# --- Fajlovi -----------------------------------------------------------------
LOG_FILE = "trades.log"
STATE_FILE = "state.json"
DATA_DIR = "data"


def validate() -> None:
    """Odbija očigledno opasne ili besmislene vrednosti pre pokretanja."""
    assert MAX_TRADE_USDT > 0, "MAX_TRADE_USDT mora biti > 0"
    assert 0 < STOP_LOSS_PCT < 0.5, "STOP_LOSS_PCT mora biti u (0, 0.5)"
    assert DAILY_LOSS_LIMIT_USDT > 0, "DAILY_LOSS_LIMIT_USDT mora biti > 0"
    assert MAX_OPEN_POSITIONS >= 1, "MAX_OPEN_POSITIONS mora biti >= 1"
    assert 0 <= FEE_RATE < 0.01, "FEE_RATE izgleda pogrešno"
    assert EMA_FAST < EMA_SLOW, "EMA_FAST mora biti manji od EMA_SLOW"
    assert SYMBOLS, "SYMBOLS ne sme biti prazno"
    assert all(s.endswith("USDT") for s in SYMBOLS), "Samo USDT spot parovi"
