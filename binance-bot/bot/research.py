"""Istraživanje strategije v2: EMA crossover + filter trenda + take-profit.

Skup varijanti je ZADAT UNAPRED i mali (28 po intervalu). Biramo na TRAIN
delu istorije, a proveravamo na TEST delu koji nije učestvovao u izboru, uz
tvrdu proveru sa dodatnim slippage-om. Što više varijanti probamo, to je veća
šansa da neka "slučajno" izgleda dobro - zato gledamo koliko ih je dobro na
TEST delu, a ne samo najbolju.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import config
from bot import data
from bot.backtest import (MIN_TRAIN_TRADES, STRESS_SLIPPAGE, TRAIN_FRACTION, _HEADER,
                          _fmt, _fmt_bh, buy_and_hold, run_backtest)
from bot.strategies.ema_cross import compute_signals

PAIRS = [(12, 26), (20, 50)]
TREND_FILTERS = [None, 200]
TAKE_PROFITS = [0.03, 0.04, 0.06]
STOP_SENSITIVITY = [0.015, 0.02, 0.03, 0.05]


@dataclass(frozen=True)
class Variant:
    fast: int
    slow: int
    trend: int | None
    tp: float | None
    sig_exit: bool    # izlaz i na obrnuti presek EMA
    reenter: bool     # ponovni ulaz dok trend traje

    @property
    def name(self) -> str:
        filt = "filtar>EMA200" if self.trend else "bez filtra"
        if self.tp is None:
            exit_ = "bez TP, izlaz na signal"
        elif self.sig_exit:
            exit_ = f"TP {self.tp:.0%} + izlaz na signal"
        else:
            exit_ = f"TP {self.tp:.0%} bracket+reentry"
        return f"EMA {self.fast}/{self.slow} {filt} | {exit_}"


def all_variants() -> list[Variant]:
    out = []
    for fast, slow in PAIRS:
        for trend in TREND_FILTERS:
            out.append(Variant(fast, slow, trend, None, True, False))
            for tp in TAKE_PROFITS:
                out.append(Variant(fast, slow, trend, tp, True, False))
                out.append(Variant(fast, slow, trend, tp, False, True))
    return out


def _signals(df: pd.DataFrame, v: Variant) -> np.ndarray:
    return compute_signals(df["close"], v.fast, v.slow, v.trend, v.reenter)


def _run(df, v, sig, start, end, **kw):
    return run_backtest(df, sig, start=start, end=end, take_profit_pct=v.tp,
                        exit_on_signal=v.sig_exit, **kw)


def _pf(m) -> str:
    return "inf" if m["profit_factor"] == float("inf") else f"{m['profit_factor']:.2f}"


def research_interval(df: pd.DataFrame, interval: str) -> list[str]:
    split = int(len(df) * TRAIN_FRACTION)
    rows = []
    for v in all_variants():
        sig = _signals(df, v)
        rows.append({
            "v": v, "sig": sig,
            "train": _run(df, v, sig, 0, split).metrics(),
            "test": _run(df, v, sig, split, len(df)).metrics(),
        })

    n = len(rows)
    lines = [
        "", "=" * 112,
        f"INTERVAL {interval} | TRAIN do {df.index[split - 1]:%Y-%m-%d} | "
        f"TEST od {df.index[split]:%Y-%m-%d} do {df.index[-1]:%Y-%m-%d}",
        "=" * 112,
        f"{'varijanta (sortirano po TRAIN neto)':<54}{'TRAIN trej.':>12}{'neto':>8}{'PF':>6}"
        f"  |{'TEST trej.':>11}{'neto':>8}{'PF':>6}{'max pad':>9}",
    ]
    for r in sorted(rows, key=lambda r: r["train"]["net_pnl"], reverse=True):
        tr, te = r["train"], r["test"]
        lines.append(f"{r['v'].name:<54}{tr['trades']:>12}{tr['net_pnl']:>8.2f}{_pf(tr):>6}"
                     f"  |{te['trades']:>11}{te['net_pnl']:>8.2f}{_pf(te):>6}{te['max_dd_usdt']:>9.2f}")

    test_pnls = sorted(r["test"]["net_pnl"] for r in rows)
    lines += ["",
              f"Pozitivno na TRAIN: {sum(r['train']['net_pnl'] > 0 for r in rows)}/{n} | "
              f"pozitivno na TEST: {sum(r['test']['net_pnl'] > 0 for r in rows)}/{n} | "
              f"medijana TEST: {test_pnls[n // 2]:.2f} | najbolja: {test_pnls[-1]:.2f} | "
              f"najgora: {test_pnls[0]:.2f} (USDT, ulog 10)"]

    eligible = [r for r in rows if r["train"]["trades"] >= MIN_TRAIN_TRADES]
    if not eligible:
        return lines + ["Nijedna varijanta nema dovoljno trejdova na TRAIN-u."]
    best = max(eligible, key=lambda r: r["train"]["net_pnl"])
    v, sig = best["v"], best["sig"]
    lines += ["", f"NAJBOLJA NA TRAIN-u: {v.name}", _HEADER,
              _fmt("train", best["train"]), _fmt("test (neviđeno)", best["test"]),
              _fmt("test + slippage 0.05%/strani",
                   _run(df, v, sig, split, len(df), slippage=STRESS_SLIPPAGE).metrics()),
              _fmt_bh("kupi-i-drži (test)", buy_and_hold(df, split, len(df)))]

    full = _run(df, v, sig, 0, len(df))
    by_year: dict[int, list[float]] = {}
    for t in full.trades:
        by_year.setdefault(t.exit_time.year, []).append(t.pnl_usdt)
    lines.append("Neto po godini (ceo period): " + " | ".join(
        f"{y}: {sum(p):+.2f} ({len(p)} trej.)" for y, p in sorted(by_year.items())))
    yearly_btc = df.groupby(df.index.year).apply(
        lambda g: g["close"].iloc[-1] / g["open"].iloc[0] - 1)
    lines.append("BTC po godinama:             " + " | ".join(
        f"{y}: {r:+.0%}" for y, r in yearly_btc.items()))

    lines += ["", "Osetljivost na stop-loss (samo informativno; bot ostaje na 2% dok ne promeniš config):",
              f"{'stop':>8}{'TRAIN neto':>12}{'TEST neto':>11}{'TEST trej.':>12}{'TEST max pad':>14}"]
    for sl in STOP_SENSITIVITY:
        tr = _run(df, v, sig, 0, split, stop_loss_pct=sl).metrics()
        te = _run(df, v, sig, split, len(df), stop_loss_pct=sl).metrics()
        lines.append(f"{sl:>8.1%}{tr['net_pnl']:>12.2f}{te['net_pnl']:>11.2f}"
                     f"{te['trades']:>12}{te['max_dd_usdt']:>14.2f}")
    return lines


def run_research(symbol: str, since: str, refresh: bool = False) -> None:
    config.validate()
    print(f"Strategija v2 ({symbol}), podaci od {since} (javni endpoint, keširano)...")
    df_1h = data.load_klines(symbol, "1h", since, refresh=refresh)
    df_4h = data.resample_ohlc(df_1h, "4h")
    print("\n".join(research_interval(df_4h, "4h")))
    print("\n".join(research_interval(df_1h, "1h")))
    print("\nNapomena: istorija nije garancija; biranje na TRAIN-u i provera na TEST-u smanjuje, "
          "ali ne uklanja rizik od prilagođavanja podacima.")
