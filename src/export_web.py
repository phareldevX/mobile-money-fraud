"""Export the data behind the project web page (docs/).

Run after notebooks/02_modelisation.ipynb (it needs models/xgb_sans_soldes.joblib):
    python -m src.export_web

Writes docs/data/demo.json (a few hundred test transactions with score, status and
SHAP drivers, plus headline figures) and copies key figures to docs/img/.
"""
from __future__ import annotations

import json
import shutil

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import FIGURES_DIR, MODELS_DIR, ROOT, SEED
from src.data import load_data, temporal_split
from src.evaluate import best_threshold_by_cost, summarize
from src.features import FEATURE_LABELS, build_features, get_xy

DOCS = ROOT / "docs"
FEATURE_SET = "sans_soldes"
FP_COST = 5_000

# Demo sample composition (enriched: real test has 0.75 % fraud).
N_FRAUD = 120
N_ALERTED_LEGIT = 60
N_RANDOM_LEGIT = 240

FIGURES = [
    "01_fraude_par_type", "03_evolution_temporelle",
    "05_courbes_pr_sans_soldes", "05_courbes_pr_avec_soldes", "06_cout_seuil",
]


def _fmt(n: float) -> str:
    return f"{n:,.0f}".replace(",", " ")


def readable(feature: str, value: float) -> tuple[str, str]:
    """Plain-French (label, value) for a SHAP driver, undoing log transforms."""
    if feature == "log_amount":
        return "Montant", _fmt(np.expm1(value))
    if feature == "dest_prev_log_amount":
        return "Montants déjà reçus par le bénéficiaire", _fmt(np.expm1(value))
    if feature == "is_transfer":
        return "Type", "TRANSFER" if value >= 0.5 else "CASH_OUT"
    if feature == "hour_of_day":
        return "Heure", f"{int(value)} h"
    if feature == "dest_prev_count":
        return "Transactions déjà reçues par le bénéficiaire", str(int(value))
    if feature == "dest_is_new":
        return "Bénéficiaire jamais vu", "oui" if value >= 0.5 else "non"
    return FEATURE_LABELS.get(feature, feature), f"{value:.2f}"


def main() -> None:
    rng = np.random.default_rng(SEED)
    feats = build_features(load_data())
    train, test, cutoff = temporal_split(feats, test_frac=0.2)
    _, valid, _ = temporal_split(train, test_frac=0.2)

    model = joblib.load(MODELS_DIR / "xgb_sans_soldes.joblib")
    X_test, y_test = get_xy(test, FEATURE_SET)
    X_val, y_val = get_xy(valid, FEATURE_SET)
    s_test = model.predict_proba(X_test)[:, 1]
    s_val = model.predict_proba(X_val)[:, 1]
    thr, _ = best_threshold_by_cost(y_val, s_val, valid["amount"].to_numpy(), FP_COST)

    # ---------------------------------------------------------------- headline figures
    amount = test["amount"].to_numpy()
    alert = s_test >= thr
    rule = test["isFlaggedFraud"].to_numpy() == 1
    fraud = y_test == 1
    m = summarize(y_test, s_test, thr)
    sensitivity = []
    for c in [1_000, 5_000, 20_000, 100_000]:
        t, _ = best_threshold_by_cost(y_val, s_val, valid["amount"].to_numpy(), c)
        r = summarize(y_test, s_test, t)
        sensitivity.append({"fp_cost": c, "threshold": t, "alerts": r["alertes"],
                            "precision": r["précision"], "recall": r["rappel"]})
    results = pd.read_csv(ROOT / "reports" / "resultats_test.csv", encoding="utf-8-sig")
    summary = {
        "threshold": thr,
        "fp_cost": FP_COST,
        "test": {
            "steps": [int(test.step.min()), int(test.step.max())],
            "transactions": int(len(test)),
            "frauds": int(fraud.sum()),
            "fraud_rate": float(fraud.mean()),
        },
        "model": {k: m[k] for k in ["PR-AUC", "précision", "rappel", "F1", "alertes", "VP", "FP", "FN"]},
        "amount_blocked_share": float(amount[fraud & alert].sum() / amount[fraud].sum()),
        "rule_amount_blocked_share": float(amount[fraud & rule].sum() / amount[fraud].sum()),
        "rule_recall": float((fraud & rule).sum() / fraud.sum()),
        "alerts_per_day": float(alert.sum() / test.step.nunique() * 24),
        "sensitivity": sensitivity,
        "results": results.to_dict(orient="records"),
    }

    # ---------------------------------------------------------------- demo sample
    df = test.assign(score=s_test, pos=np.arange(len(test)))
    frauds = df[df.isFraud == 1]
    # Legit volume collapses late in the test period while fraud stays flat. Sample legit
    # rows with weights that give them the same time profile as frauds, so the replay
    # mixes both all along instead of opening with a long run of legit transactions.
    fraud_per_step = frauds.step.value_counts()

    def legit_sample(pool: pd.DataFrame, n: int) -> pd.DataFrame:
        per_step = pool.step.map(pool.step.value_counts())
        weights = pool.step.map(fraud_per_step).fillna(0) / per_step
        return pool.sample(n, weights=weights, random_state=SEED)

    pick = pd.concat([
        frauds.sample(N_FRAUD, random_state=SEED),
        legit_sample(df[(df.isFraud == 0) & (df.score >= thr)], N_ALERTED_LEGIT),
        legit_sample(df[(df.isFraud == 0) & (df.score < thr)], N_RANDOM_LEGIT),
    ]).sort_values(["step", "pos"])

    # Global importance (mean |SHAP|) on a random sample of the full test period.
    X_glob = X_test.sample(n=min(5000, len(X_test)), random_state=SEED)
    glob_vals = np.abs(shap.TreeExplainer(model)(X_glob).values).mean(axis=0)
    global_importance = sorted(
        ({"f": readable(c, 0)[0], "v": round(float(v), 3)} for c, v in zip(X_glob.columns, glob_vals)),
        key=lambda d: -d["v"],
    )
    summary["global_importance"] = global_importance

    X_pick, _ = get_xy(pick, FEATURE_SET)
    expl = shap.TreeExplainer(model)(X_pick)
    names = list(X_pick.columns)

    rows = []
    for i, (_, r) in enumerate(pick.iterrows()):
        vals = expl.values[i]
        top = np.argsort(-np.abs(vals))[:4]
        rows.append({
            "step": int(r.step),
            "day": int(r.step // 24) + 1,
            "hour": int(r.step % 24),
            "type": str(r["type"]),
            "amount": round(float(r.amount), 2),
            "dest": str(r.nameDest),
            "dest_prev": int(r.dest_prev_count),
            "score": round(float(r.score), 4),
            "fraud": int(r.isFraud),
            "rule": int(r.isFlaggedFraud),
            "shap": [
                dict(zip(("f", "v"), readable(names[j], float(X_pick.iloc[i, j]))),
                     c=round(float(vals[j]), 3))
                for j in top
            ],
        })
    # Shuffle within each step so the feed does not show long runs of one class.
    order = pd.DataFrame({"step": [r["step"] for r in rows], "u": rng.random(len(rows))})
    rows = [rows[k] for k in order.sort_values(["step", "u"]).index]

    DOCS.joinpath("data").mkdir(parents=True, exist_ok=True)
    payload = {"summary": summary, "sample": {
        "n_fraud": N_FRAUD, "n_alerted_legit": N_ALERTED_LEGIT, "n_random_legit": N_RANDOM_LEGIT,
    }, "transactions": rows}
    (DOCS / "data" / "demo.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    img = DOCS / "img"
    img.mkdir(exist_ok=True)
    for name in FIGURES:
        shutil.copy(FIGURES_DIR / f"{name}.png", img / f"{name}.png")
    print(f"{len(rows)} transactions exportées, seuil {thr:.4f} -> {DOCS}")


if __name__ == "__main__":
    main()
