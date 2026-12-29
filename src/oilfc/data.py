"""Price data: download, cache, validate.

Design notes
------------
* The WTI trading calendar is the master index; other assets are forward-filled onto it
  (limit 3 days). Forward-fill only ever uses past values, so it cannot leak the future.
* Downloads are cached to parquet. If a refresh fails (e.g. yfinance rate limiting) and a
  cache exists, the cache is used with a warning instead of crashing.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

TICKERS: dict[str, str] = {
    "wti": "CL=F",
    "brent": "BZ=F",
    "dxy": "DX-Y.NYB",
    "ovx": "^OVX",
    "spx": "^GSPC",
    "natgas": "NG=F",
}
TARGET_ASSET = "wti"


def _download_one(
    ticker: str,
    start: str,
    end: str | None,
    retries: int = 4,
    backoff: float = 5.0,
) -> pd.Series:
    """Download one ticker's close series, retrying with exponential backoff."""
    import yfinance as yf

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            raw = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
            if raw is not None and len(raw) > 0:
                close = raw["Close"]
                if isinstance(close, pd.DataFrame):
                    close = close.iloc[:, 0]
                close = close.astype("float64").dropna()
                idx = pd.to_datetime(close.index)
                if idx.tz is not None:
                    idx = idx.tz_localize(None)
                close.index = idx.normalize()
                return close[~close.index.duplicated(keep="last")].sort_index()
            last_err = RuntimeError(f"empty download for {ticker}")
        except Exception as exc:  # noqa: BLE001 - yfinance raises many exception types
            last_err = exc
        wait = backoff * (2**attempt)
        log.warning("download %s failed (%s); retry in %.0fs", ticker, last_err, wait)
        time.sleep(wait)
    raise RuntimeError(f"could not download {ticker}: {last_err}")


def download_prices(
    start: str = "2000-01-01",
    end: str | None = None,
    tickers: dict[str, str] | None = None,
    retries: int = 4,
    backoff: float = 5.0,
) -> pd.DataFrame:
    """Download all tickers and align them onto the WTI trading calendar."""
    tickers = tickers or TICKERS
    if TARGET_ASSET not in tickers:
        raise ValueError(f"tickers must include '{TARGET_ASSET}'")

    target = _download_one(tickers[TARGET_ASSET], start, end, retries, backoff)
    frame = pd.DataFrame({TARGET_ASSET: target})
    for name, ticker in tickers.items():
        if name == TARGET_ASSET:
            continue
        try:
            series = _download_one(ticker, start, end, retries, backoff)
        except RuntimeError as exc:
            log.warning("skipping optional asset %s: %s", name, exc)
            continue
        frame[name] = series.reindex(frame.index.union(series.index)).ffill(limit=3).reindex(
            frame.index
        )
    return frame


def load_prices(
    cache_path: str | Path = "data/prices.parquet",
    start: str = "2000-01-01",
    end: str | None = None,
    refresh: bool = False,
    tickers: dict[str, str] | None = None,
    retries: int = 4,
    backoff: float = 5.0,
) -> pd.DataFrame:
    """Load prices from cache, or download (and cache) them.

    Services should pass small ``retries``/``backoff`` so a data-provider outage cannot stall
    startup. A refresh that comes back *worse* than the cache (missing columns, or older data)
    is rejected and the cache is kept.
    """
    cache = Path(cache_path)
    if cache.exists() and not refresh:
        log.info("loading cached prices from %s", cache)
        return pd.read_parquet(cache)
    try:
        frame = download_prices(
            start=start, end=end, tickers=tickers, retries=retries, backoff=backoff
        )
    except Exception as exc:
        if cache.exists():
            log.warning("refresh failed (%s); falling back to cache %s", exc, cache)
            return pd.read_parquet(cache)
        raise
    if cache.exists():
        old = pd.read_parquet(cache)
        lost = set(old.columns) - set(frame.columns)
        if lost or frame.index[-1] < old.index[-1]:
            log.warning(
                "refresh looks degraded (lost columns %s, newest %s vs cached %s); keeping cache",
                sorted(lost), frame.index[-1].date(), old.index[-1].date(),
            )
            return old
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache)
    return frame


def validate_prices(df: pd.DataFrame, min_rows: int = 1500) -> dict:
    """Hard-fail on structural problems; return a report on soft ones."""
    if TARGET_ASSET not in df.columns:
        raise ValueError(f"missing target column '{TARGET_ASSET}'")
    if not df.index.is_monotonic_increasing:
        raise ValueError("index must be sorted ascending")
    if df.index.has_duplicates:
        raise ValueError("index has duplicate dates")
    if len(df) < min_rows:
        raise ValueError(f"only {len(df)} rows; need at least {min_rows}")
    return {
        "rows": len(df),
        "start": str(df.index[0].date()),
        "end": str(df.index[-1].date()),
        "missing_pct": (df.isna().mean() * 100).round(2).to_dict(),
        "nonpositive_wti_days": int((df[TARGET_ASSET] <= 0).sum()),
    }
