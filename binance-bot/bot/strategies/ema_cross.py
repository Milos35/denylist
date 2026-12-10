"""EMA crossover (trend-following) signali.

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


def compute_signals(close: pd.Series, fast: int, slow: int) -> np.ndarray:
    """Vraća niz iste dužine kao `close`: +1 kupi, -1 prodaj, 0 ništa.

    +1 na svećici u kojoj je brza EMA prešla iznad spore, -1 kad je prešla
    ispod. Prvih `slow` svećica je zagrevanje EMA i tu nema signala.
    """
    if not 0 < fast < slow:
        raise ValueError("potrebno je 0 < fast < slow")
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    above = (ema_fast > ema_slow).to_numpy()

    signals = np.zeros(len(close), dtype=np.int8)
    crossed_up = above[1:] & ~above[:-1]
    crossed_down = ~above[1:] & above[:-1]
    signals[1:][crossed_up] = BUY
    signals[1:][crossed_down] = SELL
    signals[:slow] = NONE
    return signals
