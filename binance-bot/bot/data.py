"""Preuzimanje istorijskih svećica sa JAVNOG Binance endpointa.

Koristi samo javne tržišne podatke (data-api.binance.vision): nema API
ključeva i nema pristupa nalogu. Ponavljanje zahteva je ovde bezbedno jer su
u pitanju samo GET čitanja - za razliku od naloga, koji se nikad ne ponavljaju
automatski.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

import config

BASE_URL = "https://data-api.binance.vision"
KLINES_PATH = "/api/v3/klines"
PAGE_LIMIT = 1000
MAX_RETRIES = 5
REQUEST_PAUSE_S = 0.15

_RAW_COLUMNS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_base", "taker_quote", "ignore",
]
_KEEP = ["open_time", "open", "high", "low", "close", "volume", "close_time"]
_PRICE_COLS = ["open", "high", "low", "close", "volume"]


def _get(session: requests.Session, params: dict) -> list:
    """GET sa ograničenim brojem pokušaja; poštuje Retry-After na 429."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = session.get(BASE_URL + KLINES_PATH, params=params, timeout=20)
        except requests.RequestException:
            if attempt == MAX_RETRIES:
                raise
            time.sleep(2 ** attempt)
            continue

        if resp.status_code == 418:  # IP ban - ne forsiramo dalje
            raise RuntimeError("Binance je privremeno blokirao IP (HTTP 418). Sačekaj pa probaj ponovo.")
        if resp.status_code == 429 or resp.status_code >= 500:
            if attempt == MAX_RETRIES:
                resp.raise_for_status()
            wait = int(resp.headers.get("Retry-After", 2 ** attempt))
            time.sleep(min(wait, 120))
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError("nedostižno")


def _fetch_range(symbol: str, interval: str, start_ms: int, end_ms: int,
                 session: requests.Session) -> list:
    rows: list = []
    cursor = start_ms
    while cursor < end_ms:
        page = _get(session, {
            "symbol": symbol, "interval": interval,
            "startTime": cursor, "endTime": end_ms, "limit": PAGE_LIMIT,
        })
        if not page:
            break
        rows.extend(page)
        if len(page) < PAGE_LIMIT:
            break
        cursor = page[-1][0] + 1  # open_time poslednje + 1ms -> sledeća sveća
        time.sleep(REQUEST_PAUSE_S)
    return rows


def _to_frame(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=_RAW_COLUMNS)[_KEEP]
    df["open_time"] = df["open_time"].astype("int64")
    df["close_time"] = df["close_time"].astype("int64")
    df[_PRICE_COLS] = df[_PRICE_COLS].astype(float)
    return df


def load_klines(symbol: str, interval: str, since: str, refresh: bool = False,
                data_dir: str | None = None) -> pd.DataFrame:
    """Vraća ZATVORENE svećice od `since` (npr. "2022-01-01") do sada.

    Rezultat je keširan u data/<SYMBOL>_<interval>_<since>.csv; sledeći put se
    dovlače samo nove svećice. Indeks je UTC vreme otvaranja sveće.
    """
    out_dir = Path(data_dir or config.DATA_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = out_dir / f"{symbol}_{interval}_{since}.csv"

    since_ms = int(pd.Timestamp(since, tz="UTC").timestamp() * 1000)
    now_ms = int(time.time() * 1000)

    cached = None
    start_ms = since_ms
    if cache.exists() and not refresh:
        cached = pd.read_csv(cache)
        if len(cached):
            start_ms = int(cached["open_time"].iloc[-1]) + 1

    with requests.Session() as session:
        rows = _fetch_range(symbol, interval, start_ms, now_ms, session)

    parts = [p for p in (cached, _to_frame(rows) if rows else None) if p is not None]
    if not parts:
        raise RuntimeError(f"Nema podataka za {symbol} {interval}")
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates("open_time").sort_values("open_time")
    df = df[df["close_time"] < now_ms]  # odbaci još nezatvorenu (tekuću) sveću
    df.to_csv(cache, index=False)

    df.index = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df.index.name = "time"
    return df[_PRICE_COLS]


def fetch_recent(symbol: str, interval: str, limit: int = 500) -> pd.DataFrame:
    """Poslednjih `limit` ZATVORENIH svećica (javni endpoint, bez ključeva).

    Kolone: open_time, close_time (ms) + open/high/low/close/volume; indeks je
    UTC vreme otvaranja sveće.
    """
    with requests.Session() as session:
        rows = _get(session, {"symbol": symbol, "interval": interval, "limit": limit})
    df = _to_frame(rows)
    df = df[df["close_time"] < int(time.time() * 1000)]  # odbaci tekuću (nezatvorenu)
    df.index = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df.index.name = "time"
    return df


class MarketFeed:
    """Izvor svećica za bota (u testovima se menja lažnim)."""

    def closed_candles(self, symbol: str, interval: str, limit: int) -> pd.DataFrame:
        return fetch_recent(symbol, interval, limit)


def resample_ohlc(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Agregira svećice u veći interval (npr. 1h -> 4h); samo kompletne grupe."""
    step = df.index.to_series().diff().mode().iloc[0]
    expected = int(pd.Timedelta(rule) // step)
    grouped = df.resample(rule, label="left", closed="left")
    out = grouped.agg({"open": "first", "high": "max", "low": "min",
                       "close": "last", "volume": "sum"})
    counts = grouped["close"].count()
    return out[counts == expected]


def count_gaps(df: pd.DataFrame) -> int:
    """Broj nedostajućih svećica (rupe u istoriji, npr. održavanje berze)."""
    step = df.index.to_series().diff().mode().iloc[0]
    full = int((df.index[-1] - df.index[0]) // step) + 1
    return full - len(df)
