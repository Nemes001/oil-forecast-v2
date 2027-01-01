"""Volatility forecasting + conformal prediction intervals.

Examples
--------
    python scripts/run_volatility.py --assets wti          # real data, full history
    python scripts/run_volatility.py                       # real data, all assets
    python scripts/run_volatility.py --synthetic           # offline demo
    python scripts/run_volatility.py --vol-models vol_mean vol_hist21 har lgbm_vol
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from oilfc.backtest import WalkForwardConfig, walk_forward
from oilfc.data import load_prices, validate_prices
from oilfc.evaluate import to_markdown
from oilfc.features import build_dataset
from oilfc.intervals import conformal_intervals, evaluate_intervals, next_interval
from oilfc.models import make_model
from oilfc.synthetic import generate_prices
from oilfc.volforecast import build_vol_dataset, evaluate_vol, latest_features


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--cache", default="data/prices.parquet")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--assets", nargs="*", default=None)
    ap.add_argument("--horizon", type=int, default=5, help="vol forecast horizon in days")
    ap.add_argument("--initial-train", type=int, default=1260)
    ap.add_argument("--refit-every", type=int, default=21)
    ap.add_argument(
        "--vol-models",
        nargs="+",
        default=["vol_mean", "vol_hist21", "ewma94", "har", "hgb_vol"],
    )
    ap.add_argument("--sigma-model", default="har", help="vol model used to scale intervals")
    ap.add_argument("--alpha", type=float, default=0.10, help="0.10 -> 90%% intervals")
    ap.add_argument("--window", type=int, default=250, help="conformal calibration window")
    ap.add_argument("--out", default="reports/volatility")
    ap.add_argument("--track", action="store_true", help="log this run to MLflow")
    ap.add_argument("--experiment", default="oilfc-volatility")
    ap.add_argument("--run-name", default=None)
    return ap.parse_args()


def plot_vol(results: dict[str, pd.DataFrame], best: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tail = 750
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ref = results[best].tail(tail)
    ax.plot(ref.index, np.exp(ref["y_true"]) * np.sqrt(252) * 100, color="black", lw=1, label="realised")
    for name in ("vol_hist21", best):
        r = results[name].tail(tail)
        ax.plot(r.index, np.exp(r["y_pred"]) * np.sqrt(252) * 100, lw=1.2, label=name)
    ax.set_ylabel("annualised vol (%)")
    ax.set_title(f"{results[best].attrs.get('h', 5)}-day-ahead volatility: forecast vs realised")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_intervals(df: pd.DataFrame, alpha: float, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = df.tail(250)
    miss = d[~d["covered"]]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.fill_between(d.index, d["lower"] * 100, d["upper"] * 100, alpha=0.25, label=f"{1 - alpha:.0%} interval")
    ax.plot(d.index, d["y_true"] * 100, ".", ms=3, color="black", label="next-day return")
    ax.plot(miss.index, miss["y_true"] * 100, "o", ms=5, color="red", label="outside interval")
    ax.set_ylabel("next-day log return (%)")
    ax.set_title("Volatility-scaled conformal intervals (last 250 days)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    prices = (
        generate_prices()
        if args.synthetic
        else load_prices(args.cache, start=args.start, refresh=args.refresh)
    )
    print("data:", validate_prices(prices))

    # ---- 1. volatility models, walk-forward ------------------------------------------------
    vol_ds = build_vol_dataset(prices, horizon=args.horizon, assets=args.assets)
    print(f"vol dataset: {len(vol_ds)} rows, {vol_ds.index[0].date()} -> {vol_ds.index[-1].date()}")
    cfg = WalkForwardConfig(
        initial_train_size=args.initial_train, refit_every=args.refit_every, gap=args.horizon - 1
    )
    results: dict[str, pd.DataFrame] = {}
    for name in args.vol_models:
        print(f"walk-forward: {name}")
        results[name] = walk_forward(vol_ds, lambda n=name: make_model(n), cfg)
        results[name].attrs["h"] = args.horizon

    vol_table = evaluate_vol(results, benchmark="vol_hist21", horizon=args.horizon)
    vol_table.to_csv(out / "metrics_volatility.csv")
    (out / "metrics_volatility.md").write_text(to_markdown(vol_table) + "\n")
    best = vol_table.drop(index="vol_hist21")["rmse_logvol"].idxmin()
    print(f"\nVOLATILITY (benchmark vol_hist21; best model: {best})\n" + to_markdown(vol_table))
    plot_vol(results, best, out / "volatility_forecast.png")

    # ---- 2. conformal prediction intervals -------------------------------------------------
    if args.sigma_model not in results:
        raise SystemExit(f"--sigma-model '{args.sigma_model}' must be one of --vol-models")
    ret_ds = build_dataset(prices, horizon=1, assets=args.assets)
    sigma = np.exp(results[args.sigma_model]["y_pred"])
    idx = ret_ds.index.intersection(sigma.index)
    y_true = ret_ds.loc[idx, "y"]
    center = pd.Series(0.0, index=idx)  # random-walk point forecast (week-1 finding)

    scaled = conformal_intervals(y_true, center, sigma.loc[idx], args.alpha, args.window)
    fixed = conformal_intervals(y_true, center, pd.Series(1.0, index=idx), args.alpha, args.window)
    fixed["sigma"] = sigma.reindex(fixed.index)  # bucket by forecast vol for a fair comparison
    int_table = evaluate_intervals(
        {f"scaled_by_{args.sigma_model}": scaled, "fixed_width": fixed}, args.alpha
    )
    int_table.to_csv(out / "metrics_intervals.csv")
    (out / "metrics_intervals.md").write_text(to_markdown(int_table) + "\n")
    scaled.to_csv(out / "intervals_scaled.csv")
    print(f"\nINTERVALS ({1 - args.alpha:.0%} target)\n" + to_markdown(int_table))
    plot_intervals(scaled, args.alpha, out / "intervals.png")

    # ---- 3. latest forecast (what the API/dashboard will serve) ----------------------------
    try:
        feats = latest_features(prices, assets=args.assets)
    except ValueError as exc:
        print(f"\nskipping latest forecast: {exc}")
    else:
        model = make_model(args.sigma_model).fit(vol_ds.drop(columns=["price", "y"]), vol_ds["y"])
        sigma_next = float(np.exp(model.predict(feats)[0]))
        lo, hi, q = next_interval(
            y_true, center, sigma.loc[idx], sigma_next, alpha=args.alpha, window=args.window
        )
        last_price = float(prices["wti"].iloc[-1])
        latest = {
            "as_of": str(feats.index[-1].date()),
            "last_close": round(last_price, 2),
            "daily_vol_pct": round(sigma_next * 100, 3),
            "annualised_vol_pct": round(sigma_next * np.sqrt(252) * 100, 1),
            f"next_day_price_{int((1 - args.alpha) * 100)}pct_interval": [
                round(last_price * float(np.exp(lo)), 2),
                round(last_price * float(np.exp(hi)), 2),
            ],
            "conformal_q": round(q, 3),
            "sigma_model": args.sigma_model,
        }
        (out / "latest_forecast.json").write_text(json.dumps(latest, indent=2) + "\n")
        print("\nLATEST FORECAST\n" + json.dumps(latest, indent=2))
    if args.track:
        from oilfc.tracking import track_run

        run_id = track_run(
            experiment=args.experiment,
            run_name=args.run_name or f"{args.sigma_model}-{'+'.join(args.assets or ['all'])}",
            params={
                "assets": args.assets or "all",
                "horizon": args.horizon,
                "initial_train": args.initial_train,
                "refit_every": args.refit_every,
                "vol_models": args.vol_models,
                "sigma_model": args.sigma_model,
                "alpha": args.alpha,
                "conformal_window": args.window,
                "synthetic": args.synthetic,
            },
            tables={"vol": vol_table, "intervals": int_table},
            artifact_dir=out,
            prices=prices,
        )
        print(f"logged to MLflow, run id {run_id}")
    print(f"\nreports written to {out}/")


if __name__ == "__main__":
    main()
