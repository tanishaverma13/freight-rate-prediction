"""Adversarial validation: can a classifier tell train rows from validation rows? Which features give it away?"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
from . import config as C


def adversarial_report(train, val, cities, daily):
    from .features import FeatureBuilder
    fb = FeatureBuilder(cities, daily, use_calendar=False)
    fb.weight_medians_ = {"all": train["weight"].median(), **train.groupby("equipment")["weight"].median().to_dict()}
    both = pd.concat([train.assign(_v=0), val.assign(_v=1)], ignore_index=True)
    X = fb._base(both).drop(columns=["mi_daily", "qs_daily"], errors="ignore")
    y = both["_v"].values
    X["city_is_new"] = (~both["pickup"].isin(set(train.pickup) | set(train.delivery)) |
                        ~both["delivery"].isin(set(train.pickup) | set(train.delivery))).astype(int)
    out = {}
    cv = StratifiedKFold(5, shuffle=True, random_state=C.SEED)
    clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, verbose=-1, random_state=C.SEED)
    def auc(cols):
        p = cross_val_predict(clf, X[cols], y, cv=cv, method="predict_proba")[:, 1]
        return roc_auc_score(y, p)
    allc = [c for c in X.columns if c != "city_is_new"]
    out["AUC all label-free features"] = auc(allc)
    out["AUC without market_index"] = auc([c for c in allc if c not in ("mi", "mi_gap")])
    out["AUC market_index only"] = auc(["mi"])
    out["AUC geography/equipment/weight/distance only"] = auc(["log_dist", "dist_ratio", "p_lat", "p_lon", "d_lat", "d_lon", "equip", "weight"])
    return out
