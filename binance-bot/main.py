"""Ulazna tačka: backtest, istraživanje strategije, pokretanje bota."""
import argparse
import os
import sys

import config
from bot import backtest, research


def cmd_run(once: bool) -> int:
    from bot.broker import DryRunBroker, LiveBroker
    from bot.client import BinanceSpot
    from bot.data import MarketFeed
    from bot.logger import setup_logging
    from bot.risk import RiskManager
    from bot.runner import Runner
    from bot import safety

    secrets = (os.getenv("BINANCE_API_KEY"), os.getenv("BINANCE_API_SECRET"))
    log = setup_logging(secrets=secrets)  # ključevi se u logu zamenjuju sa ***
    try:
        config.validate()
        mode = safety.resolve_mode(config.LIVE, config.DRY_RUN)
        if mode.dry_run:
            broker = DryRunBroker()
        else:
            key, secret = safety.load_credentials()
            broker = LiveBroker(BinanceSpot(key, secret, testnet=mode.testnet))
        runner = Runner(broker, RiskManager(mode.state_path), MarketFeed(), mode)
        return runner.run(once=once)
    except safety.SafetyError as exc:
        log.error("%s", exc)
        return 1
    except Exception:  # noqa: BLE001
        log.exception("Neočekivana greška pri pokretanju")
        return 1


def cmd_clear_halt() -> int:
    from bot.risk import RiskManager
    from bot.safety import Mode
    path = Mode.from_config().state_path
    risk = RiskManager(path)
    if not risk.kill_switch:
        print(f"Kill-switch nije aktivan ({path}).")
        return 0
    print(f"Kill-switch ({path}): {risk.kill_switch}")
    print("Pre brisanja PROVERI na berzi da nema nezaštićenih pozicija ni otvorenih naloga.")
    if input("Ukucaj DA za brisanje kill-switcha: ").strip() != "DA":
        print("Nije obrisano.")
        return 1
    risk.clear_kill_switch()
    print("Kill-switch obrisan.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Binance spot bot (učenje/testiranje)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    bt = sub.add_parser("backtest", help="backtest EMA crossover na istorijskim podacima")
    bt.add_argument("--symbol", default=config.SYMBOLS[0])
    bt.add_argument("--since", default="2022-01-01", help="početak istorije, YYYY-MM-DD")
    bt.add_argument("--refresh", action="store_true", help="ignoriši keš i preuzmi ponovo")

    rs = sub.add_parser("research", help="strategija v2: filter trenda + take-profit (train/test)")
    rs.add_argument("--symbol", default=config.SYMBOLS[0])
    rs.add_argument("--since", default="2022-01-01")
    rs.add_argument("--refresh", action="store_true")

    run = sub.add_parser("run", help="pokreni bota (podrazumevano TESTNET + DRY_RUN, vidi .env)")
    run.add_argument("--once", action="store_true", help="samo jedan korak pa izlaz")

    sub.add_parser("clear-halt", help="ručno obriši kill-switch posle provere stanja na berzi")

    args = parser.parse_args()
    if args.cmd == "backtest":
        backtest.run_report(args.symbol, args.since, refresh=args.refresh)
    elif args.cmd == "research":
        research.run_research(args.symbol, args.since, refresh=args.refresh)
    elif args.cmd == "run":
        sys.exit(cmd_run(args.once))
    elif args.cmd == "clear-halt":
        sys.exit(cmd_clear_halt())


if __name__ == "__main__":
    main()
