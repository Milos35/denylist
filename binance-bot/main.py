"""Ulazna tačka. Korak 2: samo backtest (trgovanje stiže u koraku 3)."""
import argparse

import config
from bot import backtest, research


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

    args = parser.parse_args()
    if args.cmd == "backtest":
        backtest.run_report(args.symbol, args.since, refresh=args.refresh)
    elif args.cmd == "research":
        research.run_research(args.symbol, args.since, refresh=args.refresh)


if __name__ == "__main__":
    main()
