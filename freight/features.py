"""Feature engineering with leak-free target encoding and a geographic cold-start fallback.

Why this file is the heart of the project
-----------------------------------------
Validation contains 8 cities (Chicago, Charlotte, Laredo, ...) and 736 lanes never seen in training, and it is
FUTURE data (Nov-Dec). So:
  * we never use the city *name* as a raw category (unseen -> garbage),
  * we encode city/lane effects as shrunk target means (out-of-fold on train),
  * unseen cities get the average effect of their k nearest KNOWN cities (geographic prior),
  * during training we randomly hide city encodings (`CITY_DROPOUT`) so the model *learns* to use the prior.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.neighbors import BallTree
from . import config as C
from .data import haversine


class FeatureBuilder:
    def __init__(self, cities: pd.DataFrame, daily: pd.DataFrame, use_quote=True, use_dow=True, use_calendar=True, use_drift=True, seed=C.SEED):
        self.cities, self.daily = cities, daily
        self.use_quote, self.use_dow, self.use_calendar, self.use_drift, self.seed = use_quote, use_dow, use_calendar, use_drift, seed

    # ---------- label-free features ----------
    def _base(self, df: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=df.index)
        X["log_dist"] = np.log(df["distance"])
        hav = haversine(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)
        X["dist_ratio"] = df["distance"] / hav            # >1.4 flags suspicious distances (data-quality signal)
        X["p_lat"], X["p_lon"], X["d_lat"], X["d_lon"] = df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon
        X["dlat"], X["dlon"] = df.delivery_lat - df.pickup_lat, df.delivery_lon - df.pickup_lon
        X["equip"] = df["equipment"].map({"Dry Van": 0, "Flatbed": 1, "Reefer": 2}).astype(int)
        X["weight"] = df["weight"].fillna(self.weight_medians_.get("all"))
        for e, m in self.weight_medians_.items():
            if e != "all":
                msk = df["weight"].isna() & (df["equipment"] == e)
                X.loc[msk, "weight"] = m
        X["weight_missing"] = df["weight"].isna().astype(int)
        mi = df["date"].map(self.daily["mi_daily"])
        X["mi_daily"] = mi
        X["mi"] = df["market_index"].fillna(mi)          # row-level value when present, daily median otherwise
        X["mi_gap"] = X["mi"] - X["mi_daily"]
        if self.use_quote:
            X["quote"] = df["quote_signal"]
            X["qs_daily"] = df["date"].map(self.daily["qs_daily"])
        if self.use_dow:
            X["dow"] = df["date"].dt.dayofweek
        if self.use_calendar:
            # Hidden quarterly cycle found in the audit: rates ramp ~5% in the last ~30 days of every quarter, then reset.
            per = df["date"].dt.to_period("Q")
            X["day_in_q"] = (df["date"] - per.dt.start_time).dt.days
            X["days_to_q_end"] = (per.dt.end_time.dt.normalize() - df["date"]).dt.days
            X["t_years"] = (df["date"] - pd.Timestamp("2025-01-01")).dt.days / 365.0
        return X

    # ---------- target encoding ----------
    @staticmethod
    def _te(keys: pd.Series, resid: pd.Series, prior: float, m: float):
        g = resid.groupby(keys).agg(["sum", "count"])
        return ((g["sum"] + prior * m) / (g["count"] + m))

    def _lane_key(self, df):
        return df["pickup"] + "->" + df["delivery"]

    def _fit_tables(self, df, resid):
        mu = resid.mean()
        self.prior_ = mu
        self.tables_ = {
            "p": self._te(df["pickup"], resid, mu, C.TE_SMOOTHING),
            "d": self._te(df["delivery"], resid, mu, C.TE_SMOOTHING),
            "l": self._te(self._lane_key(df), resid, mu, C.TE_SMOOTHING),
        }
        # geographic prior for ANY city (known or not): mean city effect of k nearest *other* known cities
        known = self.cities.loc[self.cities.index.isin(self.tables_["p"].index)]
        self._tree = BallTree(np.radians(known[["lat", "lon"]].values), metric="haversine")
        self._known_names = known.index.values
        self._city_eff = (self.tables_["p"].reindex(known.index) + self.tables_["d"].reindex(known.index)) / 2

    def geo_prior(self, city_names: pd.Series) -> pd.Series:
        pts = self.cities.loc[city_names.values, ["lat", "lon"]].values
        _, idx = self._tree.query(np.radians(pts), k=C.KNN_CITIES + 1)
        eff = self._city_eff.values
        out = []
        for name, row in zip(city_names.values, idx):
            nb = [i for i in row if self._known_names[i] != name][: C.KNN_CITIES]
            out.append(eff[nb].mean())
        return pd.Series(out, index=city_names.index)

    def _apply_tables(self, df, drop_mask=None):
        p = df["pickup"].map(self.tables_["p"]); d = df["delivery"].map(self.tables_["d"])
        l = self._lane_key(df).map(self.tables_["l"])
        gp, gd = self.geo_prior(df["pickup"]), self.geo_prior(df["delivery"])
        p_unseen, d_unseen = p.isna(), d.isna()
        l_unseen = l.isna()
        p, d = p.fillna(gp), d.fillna(gd)                # cold-start: geographic prior replaces missing city effect
        if drop_mask is not None:                        # training-time cold-start simulation
            p = p.where(~drop_mask, gp); d = d.where(~drop_mask, gd)
            l = l.where(~drop_mask)
            l_unseen = l_unseen | drop_mask
        l = l.fillna((p + d) / 2)                        # unseen lane -> mean of its two city effects
        return pd.DataFrame({"te_pickup": p, "te_delivery": d, "te_lane": l, "geo_pickup": gp, "geo_delivery": gd,
                             "lane_unseen": l_unseen.astype(int)}, index=df.index)

    def _design(self, X):
        cols = [np.ones(len(X)), X["log_dist"], X["log_dist"] ** 2, X["equip"] == 1, X["equip"] == 2, np.log(X["mi"])]
        if self.use_calendar and self.use_drift:
            cols.append(X["t_years"])      # linear level drift -> the only part that must EXTRAPOLATE into Nov-Dec
        return np.column_stack(cols).astype(float)

    def _residual(self, df, y_logrpm):
        """Residual of log rate-per-mile after removing the plain distance x equipment (x time-drift) trend."""
        X = self._base(df)
        A = self._design(X)
        self.trend_coef_ = np.linalg.lstsq(A, y_logrpm.values, rcond=None)[0]
        return y_logrpm - A @ self.trend_coef_

    # ---------- public API ----------
    def fit_transform(self, df: pd.DataFrame, y_logrpm: pd.Series):
        self.weight_medians_ = {"all": df["weight"].median(), **df.groupby("equipment")["weight"].median().to_dict()}
        resid = self._residual(df, y_logrpm)
        self._fit_tables(df, resid)                      # full tables (used at inference time)
        # out-of-fold tables for the training rows -> no row ever sees its own label in its encoding
        rng = np.random.RandomState(self.seed)
        oof = []
        for tr, va in KFold(C.TE_FOLDS, shuffle=True, random_state=self.seed).split(df):
            fb = FeatureBuilder(self.cities, self.daily, self.use_quote, self.use_dow, self.use_calendar, self.use_drift, self.seed)
            fb.weight_medians_ = self.weight_medians_
            fb._fit_tables(df.iloc[tr], resid.iloc[tr])
            drop = pd.Series(rng.rand(len(va)) < C.CITY_DROPOUT, index=df.index[va])
            oof.append(fb._apply_tables(df.iloc[va], drop))
        te = pd.concat(oof).loc[df.index]
        X = pd.concat([self._base(df), te], axis=1)
        self.columns_ = list(X.columns)
        return X

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X = pd.concat([self._base(df), self._apply_tables(df)], axis=1)
        return X[self.columns_]

    def trend(self, X: pd.DataFrame) -> np.ndarray:
        return self._design(X) @ self.trend_coef_
