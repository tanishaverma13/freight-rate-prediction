# Freight Rate Prediction Challenge

Predicts `posted_rate` for 12,000 future loads, with validation built around the two things that make this
dataset tricky: **the test set is the future (Nov-Dec 2025)** and **it contains 8 cities never seen in training**.

## Run (Windows PowerShell / macOS / Linux)
```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py               # ~6-8 min: validation, final fit, predictions, December chart, scorer
python -m freight.report        # builds report.pdf
python -m pytest -q tests
```
Quick run (skip the slow cross-validation, ~1 min): `python -m freight.pipeline --stage final`

Outputs: `validation_predictions.csv`, `scorer_results/candidate_december.png`, `report.pdf`, `outputs/` (CV table, audit, figures).
The pipeline calls the provided `score.py` itself at the end.

## Layout
| Path | Role |
|---|---|
| `freight/data.py` | loading, label-free cleaning, daily market table, city table |
| `freight/features.py` | features, leak-free target encoding, geographic fallback for unseen cities, calendar features |
| `freight/model.py` | label-outlier detector, LightGBM Huber model, drift/no-drift blend |
| `freight/validate.py` | walk-forward, quarter-ahead and cold-city validation + metrics |
| `freight/adversarial.py` | adversarial validation (train vs validation) |
| `freight/pipeline.py` | orchestration, figures, calls `score.py` |
| `docs/STUDY_GUIDE.md` | explanation of every decision |

## Key findings
1. Validation = future + new cities -> random K-fold would lie; walk-forward + cold-city CV used.
2. ~677 corrupted labels (rates 5-10x too high/low), removed via out-of-fold residual gap.
3. Negative / capped / missing weights and missing market_index repaired.
4. **Hidden quarterly cycle**: rates surge ~5% in the last month of every quarter and reset. Not explained by market_index. Modelling it halves error (clean MAPE ~3.6% -> ~1.6%) and shapes the December chart.
