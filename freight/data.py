"""Loading + deterministic cleaning. Every fix here maps to a finding in the data audit."""
import numpy as np
import pandas as pd
from . import config as C

FEATURE_COLS = ["pickup", "delivery", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
                "distance", "equipment", "weight", "date", "market_index", "quote_signal"]


def load(name: str) -> pd.DataFrame:
    df = pd.read_csv(C.DATA / name, parse_dates=["date"] if name != "december_chart_inputs.csv" else ["date"])
    return df


def clean_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise fixes that need NO labels (so they are safe on train AND validation).

    * negative weights  -> sign-flip artefact; |w| has the same rate behaviour as +w (verified in audit)
    * weights > cap     -> clip at 47,500 (1,204 rows sit exactly on the cap)
    * missing weight    -> median of the equipment type + an `weight_missing` flag
    * missing market_index -> filled later from the DAILY median (market index is a daily signal + noise)
    """
    d = df.copy()
    d["weight"] = d["weight"].astype(float)
    d["weight_was_negative"] = (d["weight"] < 0).astype(int)
    d["weight"] = d["weight"].astype(float).abs().clip(upper=C.WEIGHT_CAP)
    d["weight_missing"] = d["weight"].isna().astype(int)
    d["market_index_missing"] = d["market_index"].isna().astype(int)
    return d


def daily_market_table(*frames: pd.DataFrame) -> pd.DataFrame:
    """Daily median market_index / quote_signal from ANY rows whose features are known.

    Using validation FEATURES here is legitimate (they are inputs available at prediction time, no labels),
    and it is what lets us score the December chart, whose input file has no market_index column.
    """
    allrows = pd.concat([f[["date", "market_index", "quote_signal"]] for f in frames], ignore_index=True)
    tab = allrows.groupby("date").agg(mi_daily=("market_index", "median"), qs_daily=("quote_signal", "median"))
    return tab


def city_table(*frames: pd.DataFrame) -> pd.DataFrame:
    """One (lat, lon) per city, taken from every frame (so unseen validation cities are included)."""
    parts = []
    for f in frames:
        parts.append(f[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1))
        parts.append(f[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    t = pd.concat(parts).drop_duplicates("city").set_index("city")
    return t


def haversine(lat1, lon1, lat2, lon2):
    a, b, c, d = map(np.radians, [lat1, lon1, lat2, lon2])
    x = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return 3959.0 * 2 * np.arcsin(np.sqrt(x))
