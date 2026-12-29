"""Train the volatility forecaster and save artifacts for the API.

    python scripts/train_forecaster.py                      # real data, OVX + boosting
    python scripts/train_forecaster.py --synthetic          # offline demo
    python scripts/train_forecaster.py --sigma-model har --assets ovx
"""

from __future__ import annotations

import argparse
import json
import logging

from oilfc.data import load_prices, validate_prices
from oilfc.forecaster import ForecasterConfig, VolForecaster
from oilfc.synthetic import generate_prices


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--cache", default="data/prices.parquet")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--assets", nargs="*", default=["ovx"])
    ap.add_argument("--sigma-model", default="hgb_vol")
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--alpha", type=float, default=0.10)
    ap.add_argument("--out", default="artifacts/vol_forecaster")
    args = ap.parse_args()

    prices = generate_prices() if args.synthetic else load_prices(args.cache, refresh=args.refresh)
    print("data:", validate_prices(prices))

    config = ForecasterConfig(
        assets=tuple(args.assets) if args.assets else None,
        horizon=args.horizon,
        sigma_model=args.sigma_model,
        alpha=args.alpha,
    )
    forecaster = VolForecaster.train(prices, config)
    path = forecaster.save(args.out)

    result = forecaster.forecast(prices)
    print(f"\nsaved artifacts to {path}/")
    print(json.dumps({k: v for k, v in forecaster.metadata.items() if k != "feature_names"}, indent=2))
    print(f"\nsmoke test -> as of {result.as_of}: daily vol {result.daily_vol:.2%}, "
          f"90% range ${result.lower_price:.2f} to ${result.upper_price:.2f}")


if __name__ == "__main__":
    main()
