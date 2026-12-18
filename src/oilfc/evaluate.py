"""Score walk-forward results against the naive benchmark and render reports."""

from __future__ import annotations

import numpy as np
import pandas as pd

from oilfc import metrics as M
from oilfc.strategy import buy_and_hold, run_strategy


def evaluate(
    results: dict[str, pd.DataFrame],
    benchmark: str = "naive",
    cost_bps: float = 2.0,
    threshold: float = 0.0,
) -> pd.DataFrame:
    if benchmark not in results:
        raise KeyError(f"benchmark '{benchmark}' missing from results")
    bench_pred = results[benchmark]["y_pred"].to_numpy()

    rows = []
    for name, res in results.items():
        y, p = res["y_true"].to_numpy(), res["y_pred"].to_numpy()
        price = res["price"].to_numpy()
        usd_err = np.abs(price * np.exp(p) - price * np.exp(y))
        dm_stat, dm_p = (
            (float("nan"), float("nan"))
            if name == benchmark
            else M.diebold_mariano(y, p, bench_pred)
        )
        strat, _ = run_strategy(res["y_true"], res["y_pred"], cost_bps=cost_bps, threshold=threshold)
        rows.append(
            {
                "model": name,
                "n_test": len(res),
                "mae_ret": M.mae(y, p),
                "price_mae_usd": float(usd_err.mean()),
                "rel_mae_vs_naive": M.relative_mae(y, p, bench_pred),
                "r2_oos_vs_naive": M.r2_oos(y, p, bench_pred),
                "dir_acc": M.directional_accuracy(y, p),
                "dm_stat": dm_stat,
                "dm_pvalue": dm_p,
                "sharpe": strat["sharpe"],
                "total_return": strat["total_return"],
                "max_drawdown": strat["max_drawdown"],
                "trades": strat["trades"],
            }
        )

    any_res = next(iter(results.values()))
    bh, _ = buy_and_hold(any_res["y_true"])
    rows.append(
        {
            "model": "buy_and_hold",
            "n_test": len(any_res),
            "sharpe": bh["sharpe"],
            "total_return": bh["total_return"],
            "max_drawdown": bh["max_drawdown"],
        }
    )
    table = pd.DataFrame(rows).set_index("model")
    for col in ("n_test", "trades"):
        table[col] = table[col].astype("Int64")
    return table


def to_markdown(df: pd.DataFrame, digits: int = 4) -> str:
    """Tiny dependency-free markdown table."""
    shown = df.reset_index()

    def fmt(v: object) -> str:
        if v is None or v is pd.NA:
            return ""
        if isinstance(v, float):
            return "" if np.isnan(v) else f"{v:.{digits}f}"
        return str(v)

    header = "| " + " | ".join(shown.columns) + " |"
    divider = "|" + "|".join("---" for _ in shown.columns) + "|"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in shown.itertuples(index=False)]
    return "\n".join([header, divider, *body])


def plot_report(
    results: dict[str, pd.DataFrame], benchmark: str, path: str, cost_bps: float = 2.0
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    bench = results[benchmark]
    bench_err = (bench["y_true"] - bench["y_pred"]) ** 2
    for name, res in results.items():
        if name == benchmark:
            continue
        cse = (bench_err - (res["y_true"] - res["y_pred"]) ** 2).cumsum()
        axes[0].plot(cse.index, cse.values, label=name)
        _, net = run_strategy(res["y_true"], res["y_pred"], cost_bps=cost_bps)
        axes[1].plot(net.index, np.exp(net.cumsum()).values, label=name)
    axes[0].axhline(0, color="grey", lw=0.8)
    axes[0].set_title("Cumulative squared-error gain vs naive (up = model beats naive)")
    axes[0].legend()
    _, bh = buy_and_hold(bench["y_true"])
    axes[1].plot(bh.index, np.exp(bh.cumsum()).values, label="buy_and_hold", color="black", lw=1)
    axes[1].set_yscale("log")
    axes[1].set_title(f"Strategy equity, log scale (long/short, {cost_bps:g} bps cost per unit turnover)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
