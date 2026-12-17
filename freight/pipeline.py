"""End-to-end pipeline.  python -m freight.pipeline --stage {cv,final,all}"""
import argparse, json, subprocess, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from . import config as C, data as D
from .model import FreightModel, BlendModel, flag_label_outliers
from .validate import run_cv, forward_splits, cold_city_splits, quarter_ahead_splits
from .adversarial import adversarial_report

FIG = C.OUT / "figures"


def load_all():
    tr = D.clean_inputs(D.load("train_test.csv")); va = D.clean_inputs(D.load("validation.csv"))
    return tr, va, D.city_table(tr, va), D.daily_market_table(tr, va)


def stage_cv(budget=10**9):
    tr, va, cities, daily = load_all()
    FIG.mkdir(parents=True, exist_ok=True)
    variants = {
        "FINAL: blend(drift, no-drift) + calendar + robust": lambda: BlendModel(cities, daily, n_seeds=1),
        "single: calendar WITH linear drift": lambda: FreightModel(cities, daily, n_seeds=1),
        "single: calendar, NO drift": lambda: FreightModel(cities, daily, n_seeds=1, use_drift=False),
        "ablation: no calendar features": lambda: FreightModel(cities, daily, n_seeds=1, use_calendar=False),
        "ablation: no label-outlier removal": lambda: BlendModel(cities, daily, n_seeds=1, drop_outliers=False),
        "ablation: no quote_signal": lambda: BlendModel(cities, daily, n_seeds=1, use_quote=False),
    }
    parts = C.OUT / "cv_parts"; parts.mkdir(parents=True, exist_ok=True)
    import time; t0 = time.time()
    splits = list(forward_splits(tr, (9, 10))) + list(quarter_ahead_splits(tr)) + list(cold_city_splits(tr, seeds=(0,)))
    for i, (lab, mk) in enumerate(variants.items()):
        f = parts / f"{i}.csv"
        if f.exists(): continue
        if time.time() - t0 > budget: print("time budget hit - rerun to continue"); return
        run_cv(tr, mk, splits, lab).to_csv(f, index=False); print("cv done:", lab, flush=True)
    R = pd.concat([pd.read_csv(parts / f"{i}.csv") for i in range(len(variants))]); R.to_csv(C.OUT / "cv_results.csv", index=False)
    adv = adversarial_report(tr, va, cities, daily)
    bad, r = flag_label_outliers(tr, cities, daily)
    audit = {"train_rows": len(tr), "val_rows": len(va), "train_dates": [str(tr.date.min().date()), str(tr.date.max().date())],
             "val_dates": [str(va.date.min().date()), str(va.date.max().date())],
             "negative_weights_train": int(tr.weight_was_negative.sum()), "negative_weights_val": int(va.weight_was_negative.sum()),
             "missing_weight_train": int(tr.weight_missing.sum()), "missing_market_index_train": int(tr.market_index_missing.sum()),
             "weight_at_cap_train": int((tr.weight == C.WEIGHT_CAP).sum()),
             "label_outliers_flagged": int(bad.sum()), "label_outliers_high": int((r[bad] > 0).sum()), "label_outliers_low": int((r[bad] < 0).sum()),
             "unseen_cities_in_val": sorted((set(va.pickup) | set(va.delivery)) - (set(tr.pickup) | set(tr.delivery))),
             "val_rows_with_unseen_city": int((~va.pickup.isin(set(tr.pickup) | set(tr.delivery)) | ~va.delivery.isin(set(tr.pickup) | set(tr.delivery))).sum()),
             "adversarial_auc": adv}
    json.dump(audit, open(C.OUT / "audit.json", "w"), indent=2)
    # figure: residual histogram (the gap that justifies the 0.35 threshold)
    fig, ax = plt.subplots(figsize=(7, 3.4)); ax.hist(r.clip(-1.6, 1.6), bins=120, color="#064A56"); ax.set_yscale("log")
    ax.axvline(C.OUTLIER_LOG_THRESHOLD, color="red", ls="--"); ax.axvline(-C.OUTLIER_LOG_THRESHOLD, color="red", ls="--")
    ax.set_title("Out-of-fold log residual: normal noise vs outlier labels"); ax.set_xlabel("log(actual / expected rate)")
    fig.tight_layout(); fig.savefig(FIG / "label_outliers.png", dpi=160); plt.close(fig)
    print(R.groupby("model")[["all_MAPE%", "clean_MAPE%", "clean_MAE", "clean_R2"]].mean().round(3))


def december_frame(cities, daily, tr):
    d = D.load("december_chart_inputs.csv")
    d = d.assign(pickup_lat=d.pickup.map(cities.lat), pickup_lon=d.pickup.map(cities.lon),
                 delivery_lat=d.delivery.map(cities.lat), delivery_lon=d.delivery.map(cities.lon),
                 market_index=np.nan, quote_signal=d.date.map(daily.qs_daily))   # december file has no market signals -> daily medians
    return D.clean_inputs(d)


def stage_final():
    tr, va, cities, daily = load_all()
    FIG.mkdir(parents=True, exist_ok=True)
    m = BlendModel(cities, daily, n_seeds=5).fit(tr)
    print("dropped label outliers:", m.n_dropped_)
    pred = m.predict(va)
    tmpl = pd.read_csv(C.DATA / "validation_predictions_template.csv")
    out = tmpl[["load_id"]].merge(pd.DataFrame({"load_id": va.load_id, "predicted_rate": np.round(pred, 2)}), on="load_id", how="left")
    assert out.predicted_rate.notna().all() and len(out) == 12000 and (out.predicted_rate > 0).all()
    out.to_csv(C.ROOT / "validation_predictions.csv", index=False)
    m.importance().to_csv(C.OUT / "feature_importance.csv")
    # ---- December
    dec_in = december_frame(cities, daily, tr)
    dec = D.load("december_chart_inputs.csv"); dec["predicted_rate"] = np.round(m.predict(dec_in), 2)
    dec["date"] = dec["date"].dt.strftime("%Y-%m-%d")
    dec.to_csv(C.OUT / "december_chart_inputs_completed.csv", index=False)
    naive = FreightModel(cities, daily, n_seeds=2, use_calendar=False).fit(tr)
    dec["naive_no_calendar"] = naive.predict(dec_in)
    dec.to_csv(C.OUT / "december_comparison.csv", index=False)
    # ---- December insight figure
    dd = pd.to_datetime(dec.date)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(dd, dec.predicted_rate, color="#064A56", lw=2.4, label="Final model (learns quarterly cycle)")
    ax.plot(dd, dec.naive_no_calendar, color="#C0392B", lw=2, ls="--", label="Typical model (market_index only)")
    ax.set_ylabel("Predicted rate ($)"); ax.set_title("Lexington -> Fort Wayne, December 2025: what changes if you find the hidden cycle")
    ax.title.set_fontsize(11); ax.legend(frameon=False); ax.grid(axis="y", alpha=.3); ax.spines[["top", "right"]].set_visible(False)
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(FIG / "december_compare.png", dpi=170); plt.close(fig)
    # ---- evidence figure: hidden quarterly cycle
    c = tr[~flag_label_outliers(tr, cities, daily)[0]].copy()
    c["y"] = np.log(c.posted_rate / c.distance); c["ld"] = np.log(c.distance)
    c["mi"] = c.market_index.fillna(c.date.map(daily.mi_daily)); c["w"] = c.weight.fillna(c.weight.median())
    lane = c.pickup + ">" + c.delivery
    cols = ["y", "ld", "mi", "w"]
    dm = c[cols] - c.groupby(lane)[cols].transform("mean")           # remove each lane's own average level
    beta = np.linalg.lstsq(dm[["ld", "mi", "w"]].values, dm.y.values, rcond=None)[0]
    c["gap"] = dm.y.values - dm[["ld", "mi", "w"]].values @ beta
    g = c.groupby("date").gap.mean() * 100
    fig, ax = plt.subplots(figsize=(9, 3.6)); ax.plot(g.index, g.values, color="#064A56")
    for q in ["2025-04-01", "2025-07-01", "2025-10-01"]: ax.axvline(pd.Timestamp(q), color="red", ls=":")
    ax.set_ylabel("Actual vs predicted rate (%)")
    ax.set_title("Prediction from lane, distance, weight and market index: actual rates run higher at each quarter end", fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); fig.savefig(FIG / "hidden_quarter_cycle.png", dpi=170); plt.close(fig)
    # ---- official scorer
    subprocess.run([sys.executable, "score.py", "--predictions", "validation_predictions.csv",
                    "--december-predictions", str(C.OUT / "december_chart_inputs_completed.csv"),
                    "--output-dir", "scorer_results"], cwd=C.ROOT, check=True)
    print(m.importance().head(12).round(4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", default="all", choices=["cv", "final", "all"])
    ap.add_argument("--budget", type=int, default=10**9); a = ap.parse_args()
    if a.stage in ("cv", "all"): stage_cv(a.budget)
    if a.stage in ("final", "all"): stage_final()
