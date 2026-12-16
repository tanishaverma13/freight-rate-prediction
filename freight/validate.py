"""Validation designed around how the test set was actually built (it is the FUTURE and has NEW cities)."""
import numpy as np
import pandas as pd
from . import config as C


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    ape = np.abs(p - y) / y
    return {"MAE": np.mean(np.abs(p - y)), "RMSE": np.sqrt(np.mean((p - y) ** 2)), "MAPE%": 100 * ape.mean(),
            "MedAPE%": 100 * np.median(ape), "R2": 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()}


def clean_mask(df):
    """EVALUATION-ONLY mask of rows whose label is not corrupted (rate within 0.5x-2x of its lane median).
    Corrupted labels are unpredictable by construction, so we report both 'all labels' and 'clean labels'."""
    lm = df.groupby(["pickup", "delivery"])["posted_rate"].transform("median")
    r = df["posted_rate"] / lm
    return (r > 0.5) & (r < 2.0)


def forward_splits(df, test_months=(7, 8, 9, 10)):
    """Walk-forward: train on everything BEFORE month m, test on month m. Mirrors 'predict the future'."""
    mo = df["date"].dt.month
    for m in test_months:
        yield f"fwd->M{m:02d}", df.index[mo < m], df.index[mo == m]


def cold_city_splits(df, n_cities=8, seeds=(0, 1, 2), test_from_month=8):
    """Hide n whole cities from training and test on loads touching them in later months -> simulates the 8 unseen
    validation cities AND the time shift simultaneously."""
    cities = np.array(sorted(set(df.pickup) | set(df.delivery)))
    mo = df["date"].dt.month
    for s in seeds:
        hid = set(np.random.RandomState(100 + s).choice(cities, n_cities, replace=False))
        touches = df.pickup.isin(hid) | df.delivery.isin(hid)
        yield f"cold-city#{s}", df.index[(~touches) & (mo < test_from_month)], df.index[touches & (mo >= test_from_month)]


def run_cv(df, make_model, splits, label=""):
    rows = []
    ok = clean_mask(df)
    for name, tr, te in splits:
        m = make_model().fit(df.loc[tr])
        p = pd.Series(m.predict(df.loc[te]), index=te)
        a = metrics(df.loc[te, "posted_rate"], p)
        c = metrics(df.loc[te][ok.loc[te]].posted_rate, p[ok.loc[te]])
        rows.append({"model": label, "split": name, "n_test": len(te), **{f"all_{k}": v for k, v in a.items()},
                     **{f"clean_{k}": v for k, v in c.items()}})
    return pd.DataFrame(rows)


def quarter_ahead_splits(df):
    """Train Jan-Jun, test the whole of Q3. The real task is the same shape: train on the past, score 1-3 months ahead."""
    mo = df["date"].dt.month
    yield "train H1 -> test Q3", df.index[mo <= 6], df.index[(mo >= 7) & (mo <= 9)]
