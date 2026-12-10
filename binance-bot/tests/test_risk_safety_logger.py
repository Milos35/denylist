import logging
from datetime import datetime, timedelta, timezone

import pytest

from bot import logger as botlogger
from bot import safety
from bot.risk import RiskManager
from bot.safety import SafetyError

# ---------------------------------------------------------------- risk -----


def make_risk(tmp_path, **kw):
    clock = {"t": datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)}
    return RiskManager(tmp_path / "state.json", now_fn=lambda: clock["t"], **kw), clock


def test_trade_amount_never_exceeds_max(tmp_path):
    risk, _ = make_risk(tmp_path)
    assert risk.clamp_trade_amount(50) == 10.0
    assert risk.clamp_trade_amount(None) == 10.0
    assert risk.clamp_trade_amount(5) == 5.0


def test_max_three_open_positions(tmp_path):
    risk, _ = make_risk(tmp_path)
    for sym in ("AUSDT", "BUSDT", "CUSDT"):
        assert risk.can_open(sym).ok
        risk.add_position(sym, {"symbol": sym})
    decision = risk.can_open("DUSDT")
    assert not decision.ok and "maksimum" in decision.reason
    assert not risk.can_open("AUSDT").ok  # ista valuta dvaput


def test_daily_loss_limit_blocks_entries_until_next_utc_day(tmp_path):
    risk, clock = make_risk(tmp_path)
    risk.add_position("BTCUSDT", {"symbol": "BTCUSDT"})
    risk.remove_position("BTCUSDT", -5.0)
    assert risk.daily_limit_hit()
    assert not risk.can_open("BTCUSDT").ok
    clock["t"] += timedelta(days=1)
    assert not risk.daily_limit_hit()
    assert risk.can_open("BTCUSDT").ok


def test_small_losses_accumulate_to_the_limit(tmp_path):
    risk, _ = make_risk(tmp_path)
    for _ in range(4):
        risk.record_pnl(-1.2)
    assert not risk.daily_limit_hit()    # -4.8
    risk.record_pnl(-0.2)
    assert risk.daily_limit_hit()        # -5.0


def test_state_survives_restart_including_daily_loss(tmp_path):
    risk, clock = make_risk(tmp_path)
    risk.record_pnl(-3.0)
    risk.add_position("BTCUSDT", {"symbol": "BTCUSDT"})
    risk.set_last_candle("BTCUSDT", 123)
    again = RiskManager(tmp_path / "state.json", now_fn=lambda: clock["t"])
    assert again.realized_pnl_today == pytest.approx(-3.0)
    assert again.position("BTCUSDT") and again.last_candle("BTCUSDT") == 123


def test_corrupt_state_is_not_silently_reset(tmp_path):
    (tmp_path / "state.json").write_text("{ nije json", encoding="utf-8")
    with pytest.raises(SafetyError):
        RiskManager(tmp_path / "state.json")


def test_kill_switch_blocks_entries(tmp_path):
    risk, _ = make_risk(tmp_path)
    risk.set_kill_switch("test")
    assert not risk.can_open("BTCUSDT").ok
    risk.clear_kill_switch()
    assert risk.can_open("BTCUSDT").ok


# -------------------------------------------------------------- safety -----


def test_live_requires_exact_confirmation_phrase():
    assert safety.confirm_live(input_fn=lambda _: "POTVRDJUJEM", print_fn=lambda *_: None)
    for wrong in ("potvrdjujem", "da", "", "POTVRDJUJEM!", "yes"):
        assert not safety.confirm_live(input_fn=lambda _, w=wrong: w, print_fn=lambda *_: None)


def test_live_confirmation_fails_closed_without_terminal():
    def no_tty(_):
        raise EOFError
    assert not safety.confirm_live(input_fn=no_tty, print_fn=lambda *_: None)


def test_resolve_mode_defaults_to_testnet_and_requires_confirmation_for_live():
    quiet = dict(print_fn=lambda *_: None)
    mode = safety.resolve_mode(live=False, dry_run=True, **quiet)
    assert mode.testnet and mode.dry_run and mode.name == "dryrun"
    mode = safety.resolve_mode(live=False, dry_run=False, **quiet)
    assert mode.testnet and not mode.dry_run and mode.name == "testnet"

    with pytest.raises(SafetyError):
        safety.resolve_mode(live=True, dry_run=False, input_fn=lambda _: "ne", **quiet)
    live = safety.resolve_mode(live=True, dry_run=False, input_fn=lambda _: "POTVRDJUJEM", **quiet)
    assert not live.testnet and not live.dry_run and live.name == "live"


def test_dry_run_never_asks_for_live_confirmation():
    def boom(_):
        raise AssertionError("ne sme da pita")
    mode = safety.resolve_mode(live=True, dry_run=True, input_fn=boom, print_fn=lambda *_: None)
    assert mode.dry_run


def test_mask_secret_reveals_nothing():
    assert "abcd1234" not in safety.mask_secret("abcd1234efgh")
    assert safety.mask_secret("") == "(nije postavljeno)"


def test_missing_credentials_error_has_no_values():
    with pytest.raises(SafetyError) as err:
        safety.load_credentials({"BINANCE_API_KEY": "tajnaVrednost123"})
    assert "tajnaVrednost123" not in str(err.value)
    assert safety.load_credentials({"BINANCE_API_KEY": "k", "BINANCE_API_SECRET": "s"}) == ("k", "s")


def test_state_files_are_separate_per_mode():
    names = {safety.Mode(True, True).state_path.name, safety.Mode(True, False).state_path.name,
             safety.Mode(False, False).state_path.name}
    assert len(names) == 3


# -------------------------------------------------------------- logger -----


def test_log_file_never_contains_keys_or_signatures(tmp_path):
    api_key, api_secret = "AKEYabcdef123456", "SECRETxyz9876543210"
    path = tmp_path / "trades.log"
    log = botlogger.setup_logging(secrets=(api_key, api_secret), log_file=str(path), console=False)
    log.info("ključ je %s", api_key)
    log.error("secret=%s url=https://x/api?symbol=BTCUSDT&signature=%s", api_secret, "a" * 64)
    try:
        raise ValueError(f"neuspeh sa {api_secret}")
    except ValueError:
        log.exception("trace")
    for handler in log.handlers:
        handler.flush()
    text = path.read_text(encoding="utf-8")
    assert api_key not in text and api_secret not in text and "a" * 64 not in text
    assert "***" in text
    logging.getLogger("bot").handlers.clear()
