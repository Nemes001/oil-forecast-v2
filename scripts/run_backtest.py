"""Run a walk-forward backtest and write a report.

Examples
--------
Real data (downloads 2000-today, cached to data/prices.parquet):
    python scripts/run_backtest.py

Longest history (WTI only):
    python scripts/run_backtest.py --assets wti

Offline demo on synthetic data (random walk, then with planted signal):
    python scripts/run_backtest.py --synthetic
    python scripts/run_backtest.py --synthetic --synthetic-ar 0.2
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from oilfc.backtest import WalkForwardConfig, walk_forward
from oilfc.data import load_prices, validate_prices
from oilfc.evaluate import evaluate, plot_report, to_markdown
from oilfc.features import build_dataset
from oilfc.models import make_model
from oilfc.synthetic import generate_prices


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--synthetic", action="store_true", help="use generated data, no network")
    ap.add_argument("--synthetic-ar", type=float, default=0.0, help="planted AR(1) coefficient")
    ap.add_argument("--cache", default="data/prices.parquet")
    ap.add_argument("--refresh", action="store_true", help="re-download even if cache exists")
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--assets", nargs="*", default=None, help="extra assets, e.g. brent dxy")
    ap.add_argument("--models", nargs="+", default=["naive", "hist_mean", "last_return", "ridge"])
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--initial-train", type=int, default=1260)
    ap.add_argument("--refit-every", type=int, default=21)
    ap.add_argument("--train-window", type=int, default=None, help="rolling window; default expanding")
    ap.add_argument("--cost-bps", type=float, default=2.0)
    ap.add_argument("--out", default="reports")
    ap.add_argument("--track", action="store_true", help="log this run to MLflow")
    ap.add_argument("--experiment", default="oilfc-returns")
    ap.add_argument("--run-name", default=None)
    return ap.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()

    if args.synthetic:
        prices = generate_prices(ar_coef=args.synthetic_ar)
    else:
        prices = load_prices(args.cache, start=args.start, refresh=args.refresh)
    print("data:", validate_prices(prices))

    dataset = build_dataset(prices, horizon=args.horizon, assets=args.assets)
    print(f"dataset: {len(dataset)} rows, {dataset.index[0].date()} -> {dataset.index[-1].date()}")

    cfg = WalkForwardConfig(
        initial_train_size=args.initial_train,
        refit_every=args.refit_every,
        train_window=args.train_window,
        gap=args.horizon - 1,
    )
    results = {}
    for name in args.models:
        print(f"walk-forward: {name}")
        results[name] = walk_forward(dataset, lambda n=name: make_model(n), cfg)

    table = evaluate(results, benchmark="naive", cost_bps=args.cost_bps)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "metrics.csv")
    (out / "metrics.md").write_text(to_markdown(table) + "\n")
    for name, res in results.items():
        res.to_csv(out / f"predictions_{name}.csv")
    plot_report(results, "naive", str(out / "report.png"), cost_bps=args.cost_bps)

    print("\n" + to_markdown(table))
    if args.track:
        from oilfc.tracking import track_run

        run_id = track_run(
            experiment=args.experiment,
            run_name=args.run_name or "+".join(args.models),
            params={
                "assets": args.assets or "wti-only-or-all",
                "models": args.models,
                "horizon": args.horizon,
                "initial_train": args.initial_train,
                "refit_every": args.refit_every,
                "train_window": args.train_window,
                "cost_bps": args.cost_bps,
                "synthetic": args.synthetic,
            },
            tables={"returns": table},
            artifact_dir=out,
            prices=prices,
        )
        print(f"logged to MLflow, run id {run_id}")
    print(f"\nreport written to {out}/")


if __name__ == "__main__":
    main()
