# 🚚 Freight Rate Prediction

Machine learning model that predicts the price (`posted_rate`) of trucking loads from lane, distance, equipment, weight, date and market signals. The project focuses on the part that usually goes wrong in practice: **validating honestly when the data to predict is in the future and includes locations the model has never seen.**

![December forecast](scorer_results/candidate_december.png)
*Predicted rate for one fixed lane (Lexington to Fort Wayne, Dry Van, 32,000 lb, 360 miles) across December 2025. Only the date changes.*

## ✨ Key Highlights

- **Time-aware validation.** Training data covers Jan-Oct 2025 and the data to score covers Nov-Dec 2025. Models are validated with walk-forward, quarter-ahead and cold-city splits instead of a random split, which would let information from the future leak into training.
- **Outlier labels handled.** About 677 of 48,000 training rates (1.4%) sit 2.3-5.8x away from what their features indicate (340 high, 337 low). Out-of-fold residuals show a clear gap between normal noise and these rows, so they are excluded from training.
- **Quarterly rate cycle.** After accounting for distance, equipment, weight, lane and market index, rates still rise through each quarter, by about 4-5% from start to end, and drop back at the start of the next. Adding calendar features lowers validation error from about 3.6% to 1.6%.
- **New cities handled with geography.** 8 of the 72 cities never appear in training. Their effect is estimated from the 3 nearest known cities.
- **Hedged time extrapolation.** The final model blends a version with a time-drift term and one without.

## 📊 Results

Cross-validation on loads whose labels are not flagged as outliers (average of 4 splits: walk-forward to Sep and to Oct, train Jan-Jun and predict Q3, and a cold-city split):

| Model variant | MAPE | MAE |
|---|---|---|
| **Final: blend + calendar + robust cleaning** | **1.64%** | **$37.8** |
| Without label-outlier removal | 1.69% | $38.8 |
| Without quote_signal | 1.67% | $38.9 |
| Calendar features, drift only | 1.91% | $45.1 |
| Calendar features, no drift only | 2.27% | $51.3 |
| Without calendar features | 3.56% | $80.7 |

Evaluated against all labels, including the roughly 1.4% of rows flagged as outliers, MAPE is about 3.9%. Those rows are far from what the features indicate and account for most of the gap to the 1.6% above.

On the held-out quarter (train Jan-Jun, predict Q3) the blend reaches 1.5% MAPE, compared with 3.4% for the drift-only model and 2.5% for the no-drift model. On the nearest-month splits the drift-only model is slightly better (1.3-1.4%), so the blend trades a little accuracy there for lower worst-case error.

![Quarterly pattern](outputs/figures/hidden_quarter_cycle.png)
Average gap between actual rates and the rate predicted from lane, distance, weight and market index (no date information). Above zero means actual rates were higher than predicted. The gap builds through each quarter and drops back at the start of the next (dotted lines).

## ⚙️ How it works

1. **Cleaning.** Negative weights are sign-flipped, weights are capped at 47,500, missing weights use the equipment median, missing market index uses the daily median.
2. **Outlier labels.** An out-of-fold gradient-boosting model flags loads whose rate is far from the expected value (log residual above 0.35). They are dropped from training.
3. **Features.** Log distance, distance versus straight-line ratio, coordinates, equipment, weight, market index, quote signal, day of week, position in the quarter, and out-of-fold target encodings for pickup city, delivery city and lane. Unseen cities fall back to the average of their nearest known cities.
4. **Model.** Target is log(rate / distance). A linear baseline (distance, equipment, market index, optional time drift) is fitted first; LightGBM with Huber loss learns the residual. The final prediction is distance x exp(baseline + residual), averaged over 5 seeds and blended 50/50 between the drift and no-drift variants.
5. **December forecast.** The December input file has no market signals, so each date uses the daily median from the validation file's input features (no labels are used).

## 📁 Project structure

```
freight/
  data.py          loading, cleaning, daily market table, city table
  features.py      feature engineering, target encoding, nearest-city fallback
  model.py         outlier detector, LightGBM model, drift/no-drift blend
  validate.py      walk-forward, quarter-ahead and cold-city splits, metrics
  adversarial.py   train-vs-validation shift check
  pipeline.py      end-to-end run, figures, calls score.py
  report.py        builds report.pdf
main.py            runs everything
score.py           provided checker and chart generator
tests/             unit tests
outputs/           CV results, audit summary, figures
```

## 🚀 Run it

The datasets are not committed in this repository. Place those files in a `data/` folder.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python main.py                  
python -m freight.report
python -m pytest -q tests
```

For a faster run that skips cross-validation: `python -m freight.pipeline --stage final`

Outputs: `validation_predictions.csv`, `scorer_results/candidate_december.png`, `report.pdf`, and the files in `outputs/`.

## ⚠️ Limitations

- The quarter-end pattern is learned from three quarters of data. If Q4 behaves differently, December predictions could be off by up to a few percent.
- Unseen cities cost some accuracy (about 1.9% error versus 1.5% on known cities).
- City coordinates in the data do not match real-world positions but are consistent with the supplied distances, so they are used as given.

## 🛠️ Tech

Python, pandas, NumPy, scikit-learn, LightGBM, Matplotlib, ReportLab.