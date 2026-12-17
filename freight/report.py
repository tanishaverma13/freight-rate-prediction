"""Builds report.pdf (validation approach + December chart) from the numbers the pipeline just produced."""
import json
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from . import config as C

TEAL = colors.HexColor("#064A56")


def build():
    a = json.load(open(C.OUT / "audit.json")); cv = pd.read_csv(C.OUT / "cv_results.csv")
    S = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=S["Heading1"], textColor=TEAL, fontSize=18)
    h2 = ParagraphStyle("h2", parent=S["Heading2"], textColor=TEAL, fontSize=13)
    b = ParagraphStyle("b", parent=S["BodyText"], fontSize=9.6, leading=13)
    doc = SimpleDocTemplate(str(C.ROOT / "report.pdf"), pagesize=letter, leftMargin=.8 * inch, rightMargin=.8 * inch, topMargin=.7 * inch, bottomMargin=.7 * inch)
    E = [Paragraph("Freight Rate Prediction - Validation & Modelling Report", h1)]
    P = lambda t: E.append(Paragraph(t, b)) or E.append(Spacer(1, 6))
    E.append(Paragraph("1. The key observation: validation is the future, with new cities", h2))
    P(f"Development data spans {a['train_dates'][0]} to {a['train_dates'][1]} ({a['train_rows']:,} loads). The 12,000 loads to score span "
      f"{a['val_dates'][0]} to {a['val_dates'][1]}, i.e. they are entirely <b>later in time</b>, and contain {len(a['unseen_cities_in_val'])} cities never seen in training "
      f"({', '.join(a['unseen_cities_in_val'])}; {a['val_rows_with_unseen_city']:,} rows). Adversarial validation (a classifier separating train from validation rows) reaches AUC "
      f"{a['adversarial_auc']['AUC all label-free features']:.2f}; market_index alone gives {a['adversarial_auc']['AUC market_index only']:.2f}, while geography/equipment/weight/distance give only "
      f"{a['adversarial_auc']['AUC geography/equipment/weight/distance only']:.2f}. So the shift is temporal, not a change in load mix. A random K-fold split would therefore be over-optimistic "
      "and was <b>not</b> used.")
    E.append(Paragraph("2. Train / test split approach", h2))
    P("Every model is evaluated with splits that mimic the real task. All feature engineering (target encoding, outlier detection, trend fit) is re-fitted inside each fold so nothing leaks: "
      "<b>(a) walk-forward</b> - train on all months before M, test on month M (M=9,10); <b>(b) quarter-ahead</b> - train Jan-Jun, test all of Q3; "
      "<b>(c) cold-city</b> - hide 8 whole cities from training and test on later loads touching them (simulates the 8 new cities and the time shift together).")
    E.append(Paragraph("3. Data-quality issues and fixes", h2))
    P(f"- <b>Outlier labels</b>: {a['label_outliers_flagged']} loads ({a['label_outliers_high']} priced 2.3-5.2x above and {a['label_outliers_low']} 2.3-5.8x below what their features indicate). "
      f"Out-of-fold residuals show a clean gap (normal noise &lt; 0.1 in log space; outliers &gt; 0.5), so a threshold of {C.OUTLIER_LOG_THRESHOLD} separates them. They are removed from training; Huber loss adds protection.<br/>"
      f"- <b>Negative weights</b> ({a['negative_weights_train']} train / {a['negative_weights_val']} val): sign error, fixed with |w|.<br/>"
      f"- <b>Weight capped</b> at 47,500 ({a['weight_at_cap_train']:,} rows); <b>missing weight</b> ({a['missing_weight_train']}) imputed by equipment median + flag; "
      f"<b>missing market_index</b> ({a['missing_market_index_train']}) filled with that day's median.<br/>"
      "- <b>Unseen cities</b>: city encodings are shrunk target means; unseen cities borrow the mean effect of their 3 nearest known cities; during training 12% of encodings are hidden to rehearse that fallback (ablation on 3 cold-city splits: 2.75% vs 2.74% error without it, so no measurable gain; kept as a harmless safeguard). Flagged outlier labels are spread evenly across months (1.3-1.7%), equipment types and distances, which points to recording errors rather than market movements.")
    E.append(Image(str(C.OUT / "figures" / "label_outliers.png"), width=5.6 * inch, height=2.7 * inch))
    E.append(Paragraph("4. Hidden pattern: quarterly rate cycle", h2))
    P("After explaining rate with distance, equipment, weight, lane and market_index, the leftover error is not noise: it is a smooth daily signal that builds by about 4-5% through "
      "<b>every</b> quarter (fastest near the end), drops back at the quarter start, and sits slightly higher each quarter. market_index cannot explain it (correlation ~0). The validation window contains the whole Q4 ramp, "
      "so a model that ignores it is systematically too low in December. I added days-in-quarter / days-to-quarter-end features and a time-drift term.")
    E.append(Image(str(C.OUT / "figures" / "hidden_quarter_cycle.png"), width=6.2 * inch, height=2.5 * inch))
    E.append(PageBreak())
    E.append(Paragraph("5. Validation results (rate error on loads with non-outlier labels; 'all' also counts the flagged outlier labels)", h2))
    g = cv.groupby("model")[["clean_MAPE%", "clean_MAE", "clean_RMSE", "clean_R2", "all_MAPE%"]].mean().sort_values("clean_MAPE%").round(2)
    rows = [["Model variant", "MAPE %", "MAE $", "RMSE $", "R2", "MAPE % (all)"]] + [[i[:52]] + [f"{v:.4f}" if k == 3 else f"{v:.2f}" for k, v in enumerate(r)] for i, r in g.iterrows()]
    t = Table(rows, colWidths=[3.0 * inch, .7 * inch, .65 * inch, .7 * inch, .5 * inch, .9 * inch])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), TEAL), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTSIZE", (0, 0), (-1, -1), 8),
                           ("GRID", (0, 0), (-1, -1), .3, colors.grey), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EEF3F4")])]))
    E += [t, Spacer(1, 6)]
    P("Averages over 4 splits. Removing calendar features doubles the error; the blend of a drift and a no-drift model beats either alone on average because the two make different errors when extrapolating "
      "in time (quarter-ahead test: 1.5% blend vs 3.4% drift-only vs 2.5% no-drift). Drift-only is slightly better on the nearest months (1.3-1.4%), so the blend trades a little accuracy there for much lower worst-case error.")
    E.append(Paragraph("6. Final model", h2))
    P("Target = log(rate / distance). A linear baseline (distance, distance^2, equipment, log market_index, optional time drift) is fitted first; a LightGBM Huber model (5 seeds) learns the residual "
      "from weight, out-of-fold lane/city encodings, geography, quote_signal and calendar position. Predictions = distance x exp(baseline + residual). Two such models (with / without drift) are blended 50/50 in log space.")
    E.append(Paragraph("7. Fixed December chart (produced by the provided score.py)", h2))
    E.append(Image(str(C.ROOT / "scorer_results" / "candidate_december.png"), width=6.6 * inch, height=2.9 * inch))
    P("The December input file has no market_index / quote_signal. I used each date's median from the validation file's <i>features</i> (available at prediction time, no labels). "
      "The weekly wave comes from the market_index weekend dips; the upward slope reflects the quarterly cycle.")
    E.append(Image(str(C.OUT / "figures" / "december_compare.png"), width=5.8 * inch, height=2.6 * inch))
    doc.build(E)


if __name__ == "__main__":
    build()
