"""Garancija da bot ne može da pozove withdraw/transfer/margin/futures."""
import re
from pathlib import Path

from bot.client import BinanceSpot, fmt, round_down

FORBIDDEN = ("withdraw", "transfer", "margin", "futures", "loan", "staking", "savings", "convert")


def test_wrapper_exposes_no_dangerous_methods():
    public = [n for n in dir(BinanceSpot) if not n.startswith("_")]
    assert public, "wrapper mora imati javne metode"
    assert not [n for n in public if any(w in n.lower() for w in FORBIDDEN)]


def test_wrapper_has_no_passthrough_to_raw_client():
    assert "__getattr__" not in BinanceSpot.__dict__
    assert "__getattribute__" not in BinanceSpot.__dict__


def test_bot_source_never_calls_dangerous_client_methods():
    pattern = re.compile(r"\.\w*(withdraw|transfer|margin|futures|loan|staking|savings)\w*\s*\(", re.I)
    offenders = []
    for path in Path(__file__).resolve().parents[1].joinpath("bot").rglob("*.py"):
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.lstrip().startswith("#") and pattern.search(line):
                offenders.append(f"{path.name}:{n}: {line.strip()}")
    assert not offenders, offenders


def test_decimal_helpers():
    from decimal import Decimal
    assert round_down("0.0001998", "0.00001") == Decimal("0.00019")
    assert round_down(53000.019, "0.01") == Decimal("53000.01")
    assert fmt(Decimal("0.00019000")) == "0.00019"
    assert fmt(Decimal("1E-5")) == "0.00001"
    assert fmt(Decimal("100")) == "100"
