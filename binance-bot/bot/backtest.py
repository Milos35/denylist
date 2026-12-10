"""Backtest EMA crossover strategije na istorijskim svećicama.

Pretpostavke (namerno konzervativne tamo gde je moguće):
  * Signal nastaje na ZATVARANJU sveće, nalog se izvršava po OTVARANJU sledeće.
  * Provizija 0.1% pri kupovini i 0.1% pri prodaji (config.FEE_RATE).
  * Ulog je fiksan (config.MAX_TRADE_USDT) i NE reinvestira se.
  * Stop-loss 2% ispod ulazne cene proverava se unutar sveće preko `low`.
    Ako sveća otvori ISPOD stopa (gap), izlaz je po ceni otvaranja.
    Pretpostavlja se da se stop popuni; u stvarnosti može da proklizi
    (zato postoji i test sa dodatnim slippage-om).
  * Jedna pozicija odjednom po simbolu. Dnevni limit gubitka (5 USDT) se ovde
    ne simulira jer ga pri ulogu od 10 USDT i stopu od 2% nikad ne bi dostigao.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import config
from bot import data
from bot.strategies.ema_cross import compute_signals


@dataclass
class Trade:
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    entry_price: float
    exit_price: float
    reason: str          # "signal" | "stop" | "tp" | "end"
    pnl_usdt: float      # neto, posle provizija
    fees_usdt: float


@dataclass
class Result:
    trades: list[Trade]
    equity: np.ndarray   # vrednost "računa" od `stake` USDT, po sveći (mark-to-market)
    stake: float
    bars_in_position: int

    def metrics(self) -> dict:
        pnls = np.array([t.pnl_usdt for t in self.trades], dtype=float)
        dd_usdt, dd_pct = max_drawdown(self.equity)
        out = {
            "trades": len(pnls),
            "win_rate": float((pnls > 0).mean()) if len(pnls) else float("nan"),
            "net_pnl": float(pnls.sum()),
            "fees": float(sum(t.fees_usdt for t in self.trades)),
            "avg_trade_pct": float(pnls.mean() / self.stake) if len(pnls) else float("nan"),
            "stops": sum(1 for t in self.trades if t.reason == "stop"),
            "tps": sum(1 for t in self.trades if t.reason == "tp"),
            "max_dd_usdt": dd_usdt,
            "max_dd_pct": dd_pct,
            "exposure": self.bars_in_position / max(len(self.equity), 1),
        }
        gross_win = pnls[pnls > 0].sum()
        gross_loss = -pnls[pnls <= 0].sum()
        if gross_loss > 0:
            out["profit_factor"] = float(gross_win / gross_loss)
        else:
            out["profit_factor"] = float("inf") if gross_win > 0 else float("nan")
        return out


def max_drawdown(equity: np.ndarray) -> tuple[float, float]:
    """(najveći pad u USDT, najveći pad kao udeo vrha) po krivoj kapitala."""
    equity = np.asarray(equity, dtype=float)
    peak = np.maximum.accumulate(equity)
    drop = peak - equity
    return float(drop.max()), float((drop / peak).max())


def _make_trade(entry_time, exit_time, entry_px, exit_px, qty, stake, fee, reason) -> Trade:
    proceeds = qty * exit_px * (1 - fee)
    return Trade(
        entry_time=entry_time, exit_time=exit_time,
        entry_price=entry_px, exit_price=exit_px, reason=reason,
        pnl_usdt=proceeds - stake,
        fees_usdt=stake * fee + qty * exit_px * fee,
    )


def run_backtest(df: pd.DataFrame, signals: np.ndarray, *, start: int = 0,
                 end: int | None = None,
                 stop_loss_pct: float = config.STOP_LOSS_PCT,
                 take_profit_pct: float | None = None,
                 exit_on_signal: bool = True,
                 fee_rate: float = config.FEE_RATE,
                 slippage: float = 0.0,
                 stake: float = config.MAX_TRADE_USDT) -> Result:
    """Simulira trgovanje po zadatim signalima na svećicama [start, end)."""
    end = len(df) if end is None else end
    o = df["open"].to_numpy(dtype=float).tolist()
    h = df["high"].to_numpy(dtype=float).tolist()
    lo = df["low"].to_numpy(dtype=float).tolist()
    c = df["close"].to_numpy(dtype=float).tolist()
    sig = np.asarray(signals).tolist()
    idx = df.index
    fee = fee_rate

    trades: list[Trade] = []
    equity: list[float] = []
    realized = 0.0
    in_pos = False
    pending = 0
    qty = entry_px = stop_px = 0.0
    tp_px = float("inf")
    entry_i = 0
    bars_in = 0

    for i in range(start, end):
        # 1) nalog iz prethodne sveće se izvršava po otvaranju ove
        if pending == 1 and not in_pos:
            entry_px = o[i] * (1 + slippage)
            qty = stake * (1 - fee) / entry_px
            stop_px = entry_px * (1 - stop_loss_pct)
            tp_px = entry_px * (1 + take_profit_pct) if take_profit_pct else float("inf")
            in_pos = True
            entry_i = i
        elif pending == -1 and in_pos:
            t = _make_trade(idx[entry_i], idx[i], entry_px, o[i] * (1 - slippage),
                            qty, stake, fee, "signal")
            trades.append(t)
            realized += t.pnl_usdt
            in_pos = False
        pending = 0

        # 2) stop-loss unutar sveće (gap ispod stopa -> izlaz po otvaranju)
        if in_pos and lo[i] <= stop_px:
            fill = min(o[i], stop_px) * (1 - slippage)
            t = _make_trade(idx[entry_i], idx[i], entry_px, fill, qty, stake, fee, "stop")
            trades.append(t)
            realized += t.pnl_usdt
            in_pos = False
        # take-profit: ako sveća dotakne i stop i TP, konzervativno važi stop
        elif in_pos and h[i] >= tp_px:
            t = _make_trade(idx[entry_i], idx[i], entry_px, tp_px * (1 - slippage),
                            qty, stake, fee, "tp")
            trades.append(t)
            realized += t.pnl_usdt
            in_pos = False

        # 3) vrednost "računa" na zatvaranju sveće
        if in_pos:
            bars_in += 1
            equity.append(stake + realized + qty * c[i] * (1 - fee) - stake)
        else:
            equity.append(stake + realized)

        # 4) signal sa zatvaranja sveće -> nalog za sledeće otvaranje
        s = sig[i]
        if s == 1 and not in_pos:
            pending = 1
        elif s == -1 and in_pos and exit_on_signal:
            pending = -1

    if in_pos:  # na kraju podataka zatvori otvorenu poziciju po poslednjem zatvaranju
        last = end - 1
        t = _make_trade(idx[entry_i], idx[last], entry_px, c[last] * (1 - slippage),
                        qty, stake, fee, "end")
        trades.append(t)
        realized += t.pnl_usdt
        equity[-1] = stake + realized

    return Result(trades=trades, equity=np.array(equity), stake=stake, bars_in_position=bars_in)


def buy_and_hold(df: pd.DataFrame, start: int, end: int, *,
                 fee_rate: float = config.FEE_RATE,
                 stake: float = config.MAX_TRADE_USDT) -> dict:
    """Referenca: kupi na početku, drži do kraja (sa provizijom na ulazu i izlazu)."""
    o = df["open"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)[start:end]
    qty = stake * (1 - fee_rate) / o[start]
    equity = qty * c * (1 - fee_rate)
    dd_usdt, dd_pct = max_drawdown(np.concatenate([[stake], equity]))
    return {"net_pnl": float(equity[-1] - stake), "max_dd_usdt": dd_usdt, "max_dd_pct": dd_pct}


# ---------------------------------------------------------------------------
# Izveštaj
# ---------------------------------------------------------------------------
FASTS = [5, 8, 10, 12, 20]
SLOWS = [20, 26, 35, 50, 100, 200]
MIN_TRAIN_TRADES = 20
TRAIN_FRACTION = 0.6
STRESS_SLIPPAGE = 0.0005  # dodatnih 0.05% po strani


def _row(label, trades, win, net, avg, pf, stops, tps, dd, expo) -> str:
    return (f"{label:<40}{trades:>7}{win:>8}{net:>11}{avg:>9}{pf:>7}"
            f"{stops:>9}{tps:>5}{dd:>18}{expo:>12}")


_HEADER = _row("", "trejd.", "win", "neto USDT", "prosek", "PF",
               "stopova", "TP", "max pad USDT (%)", "u poziciji")


def _fmt(label: str, m: dict) -> str:
    pf = m["profit_factor"]
    return _row(label, m["trades"], f"{m['win_rate'] * 100:.1f}%", f"{m['net_pnl']:.2f}",
                f"{m['avg_trade_pct'] * 100:.2f}%",
                "inf" if pf == float("inf") else f"{pf:.2f}", m["stops"], m["tps"],
                f"{m['max_dd_usdt']:.2f} ({m['max_dd_pct'] * 100:.1f}%)",
                f"{m['exposure'] * 100:.0f}%")


def _fmt_bh(label: str, b: dict) -> str:
    return _row(label, "-", "-", f"{b['net_pnl']:.2f}", "-", "-", "-", "-",
                f"{b['max_dd_usdt']:.2f} ({b['max_dd_pct'] * 100:.1f}%)", "100%")


def evaluate_interval(df: pd.DataFrame, interval: str) -> list[str]:
    split = int(len(df) * TRAIN_FRACTION)
    lines = [
        "",
        "=" * 100,
        f"INTERVAL {interval} | {len(df)} svećica | {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d} "
        f"| rupa u podacima: {data.count_gaps(df)}",
        f"TRAIN (biranje parametara): {df.index[0]:%Y-%m-%d} -> {df.index[split - 1]:%Y-%m-%d} | "
        f"TEST (provera na neviđenim podacima): {df.index[split]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}",
        "=" * 100,
    ]

    # 1) podrazumevani parametri iz config.py
    default_sig = compute_signals(df["close"], config.EMA_FAST, config.EMA_SLOW)
    name = f"EMA {config.EMA_FAST}/{config.EMA_SLOW}"
    lines += ["", f"A) Podrazumevano ({name}), stop-loss {config.STOP_LOSS_PCT:.0%}, provizija "
              f"{config.FEE_RATE:.1%}/strani, ulog {config.MAX_TRADE_USDT:.0f} USDT", _HEADER]
    for label, s, e in (("ceo period", 0, len(df)), ("train", 0, split), ("test", split, len(df))):
        lines.append(_fmt(f"{name} {label}", run_backtest(df, default_sig, start=s, end=e).metrics()))
        lines.append(_fmt_bh("   kupi-i-drži (referenca)", buy_and_hold(df, s, e)))

    # 2) pretraga parametara: biramo na TRAIN, proveravamo na TEST
    rows = []
    for fast in FASTS:
        for slow in SLOWS:
            if fast >= slow:
                continue
            sig = compute_signals(df["close"], fast, slow)
            tr = run_backtest(df, sig, start=0, end=split).metrics()
            te = run_backtest(df, sig, start=split, end=len(df)).metrics()
            rows.append({"fast": fast, "slow": slow, "sig": sig,
                         "train": tr, "test": te})

    n = len(rows)
    train_pos = sum(r["train"]["net_pnl"] > 0 for r in rows)
    test_pos = sum(r["test"]["net_pnl"] > 0 for r in rows)
    test_pnls = sorted(r["test"]["net_pnl"] for r in rows)
    lines += [
        "",
        f"B) Pretraga parametara ({n} kombinacija brza/spora EMA)",
        f"   pozitivno na TRAIN: {train_pos}/{n} | pozitivno na TEST: {test_pos}/{n} | "
        f"medijana TEST neto: {test_pnls[n // 2]:.2f} USDT | "
        f"najbolja TEST: {test_pnls[-1]:.2f} | najgora TEST: {test_pnls[0]:.2f}",
    ]

    eligible = [r for r in rows if r["train"]["trades"] >= MIN_TRAIN_TRADES]
    if not eligible:
        lines.append("   nijedna kombinacija nema dovoljno trejdova na TRAIN-u.")
        return lines
    best = max(eligible, key=lambda r: r["train"]["net_pnl"])
    bname = f"EMA {best['fast']}/{best['slow']}"
    lines += ["", f"C) Najbolja na TRAIN-u: {bname} -> kako stoji na neviđenom TEST periodu", _HEADER,
              _fmt(f"{bname} train", best["train"]),
              _fmt(f"{bname} test", best["test"]),
              _fmt(f"{bname} test +slippage", run_backtest(
                  df, best["sig"], start=split, end=len(df), slippage=STRESS_SLIPPAGE).metrics()),
              _fmt_bh("   kupi-i-drži (test)", buy_and_hold(df, split, len(df)))]
    return lines


def run_report(symbol: str, since: str, refresh: bool = False) -> None:
    config.validate()
    print(f"Preuzimam {symbol} 1h svećice od {since} (javni endpoint, bez ključeva)...")
    df_1h = data.load_klines(symbol, "1h", since, refresh=refresh)
    df_4h = data.resample_ohlc(df_1h, "4h")
    print("\n".join(evaluate_interval(df_1h, "1h")))
    print("\n".join(evaluate_interval(df_4h, "4h (iz 1h)")))
    print("\nNapomena: backtest je istorija, ne garancija. Provizija i stop su uračunati; "
          "kupi-i-drži je referenca, ne strategija koju bot koristi.")
