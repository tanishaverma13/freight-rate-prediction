"""Training / inference wrapper: label-outlier removal -> feature build -> robust GBM on log rate-per-mile."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from . import config as C
from .features import FeatureBuilder


def log_rpm(df):
    return np.log(df["posted_rate"] / df["distance"])


def flag_label_outliers(df, cities, daily, threshold=C.OUTLIER_LOG_THRESHOLD, use_quote=True):
    """Detect outlier labels with an out-of-fold robust model (no row judges itself).

    A load whose posted rate is far from what a robust model expects given distance/equipment/market/lane
    (|log residual| > threshold, i.e. rate off by >~40%) is treated as an anomalous record rather than signal.
    """
    y = log_rpm(df)
    fb = FeatureBuilder(cities, daily, use_quote=use_quote, use_calendar=False)
    X = fb.fit_transform(df, y)
    resid = y - fb.trend(X)
    from sklearn.model_selection import KFold
    oof = np.zeros(len(df))
    p = dict(C.LGB_PARAMS, n_estimators=250, learning_rate=0.08)
    for tr, va in KFold(5, shuffle=True, random_state=C.SEED).split(X):
        m = lgb.LGBMRegressor(**p).fit(X.iloc[tr], resid.iloc[tr])
        oof[va] = m.predict(X.iloc[va])
    r = resid.values - oof
    return pd.Series(np.abs(r) > threshold, index=df.index), pd.Series(r, index=df.index)


class FreightModel:
    def __init__(self, cities, daily, use_quote=True, use_dow=True, use_calendar=True, use_drift=True, drop_outliers=True, n_seeds=3, params=None):
        self.cities, self.daily = cities, daily
        self.use_quote, self.use_dow, self.use_calendar, self.use_drift, self.drop_outliers = use_quote, use_dow, use_calendar, use_drift, drop_outliers
        self.n_seeds, self.params = n_seeds, params or C.LGB_PARAMS

    def fit(self, df):
        df = df.copy()
        if self.drop_outliers:
            bad, _ = flag_label_outliers(df, self.cities, self.daily, use_quote=self.use_quote)
            self.n_dropped_ = int(bad.sum())
            df = df.loc[~bad]
        else:
            self.n_dropped_ = 0
        y = log_rpm(df)
        self.fb = FeatureBuilder(self.cities, self.daily, self.use_quote, self.use_dow, self.use_calendar, self.use_drift)
        X = self.fb.fit_transform(df, y)
        r = y - self.fb.trend(X)
        self.models = [lgb.LGBMRegressor(**dict(self.params, random_state=C.SEED + s)).fit(X, r) for s in range(self.n_seeds)]
        self.X_train_cols_ = X.columns
        return self

    def predict(self, df):
        X = self.fb.transform(df)
        r = np.mean([m.predict(X) for m in self.models], axis=0)
        return np.exp(self.fb.trend(X) + r) * df["distance"].values

    def importance(self):
        imp = np.mean([m.booster_.feature_importance("gain") for m in self.models], axis=0)
        return pd.Series(imp / imp.sum(), index=self.X_train_cols_).sort_values(ascending=False)


class BlendModel:
    """Geometric blend of a model WITH a linear time-drift term and one WITHOUT it.

    Drift helps when 9+ months of history exist (it extrapolates the slow upward level), but is risky with little
    history; the no-drift model is flat-but-safe. Blending hedges the one assumption that has to extrapolate."""
    def __init__(self, cities, daily, n_seeds=3, w_drift=0.5, **kw):
        self.w = w_drift
        self.a = FreightModel(cities, daily, n_seeds=n_seeds, use_drift=True, **kw)
        self.b = FreightModel(cities, daily, n_seeds=n_seeds, use_drift=False, **kw)

    def fit(self, df):
        self.a.fit(df); self.b.fit(df); self.n_dropped_ = self.a.n_dropped_; return self

    def predict(self, df):
        return np.exp(self.w * np.log(self.a.predict(df)) + (1 - self.w) * np.log(self.b.predict(df)))

    def importance(self):
        return self.a.importance()
