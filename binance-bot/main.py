"""Ulazna tačka. Korak 2: samo backtest (trgovanje stiže u koraku 3)."""
import argparse

import config
from bot import backtest


def main() -> None:
    parser = argparse.ArgumentParser(description="Binance spot bot (učenje/testiranje)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    bt = sub.add_parser("backtest", help="backtest EMA crossover na istorijskim podacima")
    bt.add_argument("--symbol", default=config.SYMBOLS[0])
    bt.add_argument("--since", default="2022-01-01", help="početak istorije, YYYY-MM-DD")
    bt.add_argument("--refresh", action="store_true", help="ignoriši keš i preuzmi ponovo")

    args = parser.parse_args()
    if args.cmd == "backtest":
        backtest.run_report(args.symbol, args.since, refresh=args.refresh)


if __name__ == "__main__":
    main()
