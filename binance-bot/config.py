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
# Izbor zasnovan na backtestu (`python main.py research`): 4h je jedini interval
# koji je na neviđenim podacima ostao blizu nule/pozitivan, 1h nije. Backtest NE
# garantuje buduću zaradu.
SYMBOLS = ["BTCUSDT"]
INTERVAL = "4h"
EMA_FAST = 20
EMA_SLOW = 50
TREND_FILTER_PERIOD = None     # npr. 200 = kupuj samo iznad EMA200 (u testu nije pomoglo)
TAKE_PROFIT_PCT = 0.06         # +6%; šalje se u OCO nalogu zajedno sa stop-lossom (obavezno)
EXIT_ON_SIGNAL = True          # izlaz i na obrnuti presek EMA (otkazuje OCO + market prodaja)

# --- Izvršavanje -------------------------------------------------------------
POLL_SECONDS = 60              # koliko često bot proverava tržište i pozicije
KLINES_LIMIT = 500             # broj svećica za računanje EMA
MAX_SIGNAL_AGE_MIN = 15        # signal stariji od ovoga se ignoriše (npr. posle restarta)
MAX_CONSECUTIVE_ERRORS = 5     # posle toliko uzastopnih neočekivanih grešaka bot staje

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
    assert TAKE_PROFIT_PCT is not None and TAKE_PROFIT_PCT > STOP_LOSS_PCT, \
        "TAKE_PROFIT_PCT mora biti postavljen i veći od STOP_LOSS_PCT (OCO nalog)"
    assert INTERVAL in ("1h", "2h", "4h", "6h", "12h", "1d"), "nepodržan INTERVAL"
    assert POLL_SECONDS >= 10, "POLL_SECONDS < 10 bi nepotrebno opterećivao API"
    assert KLINES_LIMIT >= max(EMA_SLOW, TREND_FILTER_PERIOD or 0) * 3, \
        "KLINES_LIMIT je premali za stabilne EMA vrednosti"
    assert SYMBOLS, "SYMBOLS ne sme biti prazno"
    assert all(s.endswith("USDT") for s in SYMBOLS), "Samo USDT spot parovi"
