"""EMA crossover (trend-following) signali, sa opcionim filterom trenda.

Ista funkcija se koristi i u backtestu i u živom botu, da se ne razilaze.
Signal se računa na ZATVARANJU sveće i izvršava tek na OTVARANJU sledeće
(nema "gledanja u budućnost").
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BUY = 1
SELL = -1
NONE = 0


def compute_signals(close: pd.Series, fast: int, slow: int,
                    trend_period: int | None = None,
                    reenter: bool = False) -> np.ndarray:
    """Vraća niz iste dužine kao `close`: +1 kupi, -1 prodaj, 0 ništa.

    Uslov ulaza: brza EMA iznad spore (i, ako je zadat `trend_period`, cena
    iznad EMA(trend_period) - ne kupuje se u opadajućem trendu).
      * reenter=False: BUY samo na sveći u kojoj uslov postaje tačan (presek).
      * reenter=True:  BUY na svakoj sveći dok je uslov tačan (bot ulazi
        ponovo posle izlaza po stop-lossu/take-profitu dok trend traje).
    SELL je presek brze ispod spore. Prvih max(slow, trend_period) svećica je
    zagrevanje EMA i tu nema signala.
    """
    if not 0 < fast < slow:
        raise ValueError("potrebno je 0 < fast < slow")
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    above = (ema_fast > ema_slow).to_numpy()

    cond = above.copy()
    warmup = slow
    if trend_period is not None:
        ema_trend = close.ewm(span=trend_period, adjust=False).mean()
        cond &= (close > ema_trend).to_numpy()
        warmup = max(slow, trend_period)

    signals = np.zeros(len(close), dtype=np.int8)
    if reenter:
        signals[cond] = BUY
    else:
        signals[1:][cond[1:] & ~cond[:-1]] = BUY
    signals[1:][~above[1:] & above[:-1]] = SELL
    signals[:warmup] = NONE
    return signals
