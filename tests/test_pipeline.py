import numpy as np, pandas as pd, pytest
from freight import data as D, config as C
from freight.features import FeatureBuilder


def test_negative_and_capped_weights():
    df = pd.DataFrame({"weight": [-30000.0, 50000.0, np.nan], "market_index": [1.0, np.nan, 1.0]})
    out = D.clean_inputs(df)
    assert out.weight.iloc[0] == 30000 and out.weight.iloc[1] == C.WEIGHT_CAP and out.weight.isna().iloc[2]
    assert out.market_index_missing.tolist() == [0, 1, 0]


def test_submission_file_is_valid():
    p = pd.read_csv(C.ROOT / "validation_predictions.csv")
    t = pd.read_csv(C.DATA / "validation_predictions_template.csv")
    assert list(p.columns) == ["load_id", "predicted_rate"] and len(p) == 12000
    assert set(p.load_id) == set(t.load_id) and (p.predicted_rate > 0).all()


def test_unseen_city_gets_geographic_prior():
    tr = D.clean_inputs(D.load("train_test.csv")); va = D.clean_inputs(D.load("validation.csv"))
    fb = FeatureBuilder(D.city_table(tr, va), D.daily_market_table(tr, va))
    y = np.log(tr.posted_rate / tr.distance)
    fb.fit_transform(tr.head(8000), y.head(8000))
    X = fb.transform(va.head(500))
    assert not X.isna().any().any()          # no NaNs even for cities absent from training
