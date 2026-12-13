"""
make_tables.py
==============
All result tables and statistical tests, computed only from the fold-level
CSVs of one execution.

    python scripts/make_tables.py --results results/paper

Outputs (``<results>/tables/``):

    table_results_<dataset>.csv       Tables 5-8  (LDA + GWO; Acc, Prec, Rec, F1 +- sd, MCC, AUC, BCa CI)
    summary_all_configs.csv           every model x reduction x optimizer, all metrics
    table_gwo_effect_full.csv         all 80 dataset x model x reduction comparisons (Section 4.3)
    table_gwo_effect_top10.csv        Table 9: ten largest Holm-significant improvements
    table_optimizer_comparison.csv    Table 10: GWO arm = main-grid GWO folds
    stats_optimizer_comparison.csv    Table 10 tests: GWO vs PSO / Random, Holm within dataset
    table_cost.csv                    Table 11: mean search / fit time per model
    table_reduction.csv               Table 14: mean F1 / AUC by dataset x reduction
    table_imbalance_ablation.csv      Table 15: undersample vs SMOTE vs none
    stats_friedman_shortlist_<ds>.csv Figure 4: mean ranks + CD for the 7-model shortlist
    stats_pairwise_<ds>.csv           Section 4.2: best configuration vs all, Wilcoxon + Holm
    audit.json                        pairing check, AUC sanity, GWO search statistics and the
                                      counts quoted in the text
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from qmlgwo.evaluate import load_folds, summarise  # noqa: E402
from qmlgwo.stats import (add_bootstrap_cis, check_pairing, gwo_effect_table,  # noqa: E402
                          holm_bonferroni, paired_comparison, cliffs_delta)
from qmlgwo.config import get_rng  # noqa: E402

QUANTUM = ["VQC", "QNN", "QSVC", "QDT"]
MODEL_ORDER = ["LogReg", "SVC", "DecisionTree", "RandomForest", "MLP", "XGBoost",
               "VQC", "QNN", "QSVC", "QDT"]
Q_ALPHA = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031,
           9: 3.102, 10: 3.164}


def read_group_files(res: Path, name: str) -> pd.DataFrame:
    frames = [load_folds(p) for p in sorted(res.glob(f"notebook_*/{name}"))]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def dataset_order(res: Path, df: pd.DataFrame) -> list[str]:
    f = res / "datasets.json"
    if f.exists():
        return [r[2] for r in json.loads(f.read_text())]
    pref = ["Bank Customer Churn", "Bank Marketing", "HR Promotion", "Loan Approval"]
    return [d for d in pref if d in set(df.dataset)] + sorted(set(df.dataset) - set(pref))


def slug(s: str) -> str:
    return s.lower().replace(" ", "_")


def portable(path) -> str:
    """Path relative to the repository root, or the bare name for external paths."""
    p = Path(path)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.name if p.is_absolute() else p.as_posix()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default=None, help="default: <results>/tables")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()

    res = Path(args.results)
    out = Path(args.out) if args.out else res / "tables"
    out.mkdir(parents=True, exist_ok=True)
    audit: dict = {"results": portable(res)}

    df = read_group_files(res, "folds_all.csv")
    if df.empty:
        raise SystemExit(f"no notebook_*/folds_all.csv under {res}")
    failures = int((df.status != "ok").sum())
    audit["n_fold_rows"] = len(df)
    audit["n_failed_rows"] = failures
    df = df[df.status == "ok"].copy()
    datasets = dataset_order(res, df)

    # ------------------------------------------------------------------ #
    # 0. pairing audit                                                    #
    # ------------------------------------------------------------------ #
    pc = check_pairing(df)
    if pc.empty:
        audit["pairing"] = ("UNVERIFIABLE: fold files have no test_hash column. "
                            "Paired tests assume identical folds.")
    else:
        n_bad = int((pc.n_distinct > 1).sum())
        audit["pairing"] = ("OK: every configuration used identical outer test folds"
                            if n_bad == 0 else f"FAILED: {n_bad} (dataset, fold) cells differ")
    print("pairing:", audit["pairing"])

    # ------------------------------------------------------------------ #
    # 1. Tables 5-8 (LDA, GWO) and the full summary                       #
    # ------------------------------------------------------------------ #
    summ = summarise(df, by=("dataset", "model", "reduction", "optimizer"))
    summ.to_csv(out / "summary_all_configs.csv", index=False)
    main_sel = df[(df.reduction == "LDA") & (df.optimizer == "gwo")]
    for ds in datasets:
        sub = main_sel[main_sel.dataset == ds]
        if sub.empty:
            continue
        g = sub.groupby("model")
        t = pd.DataFrame({
            "Accuracy": g.accuracy.mean(), "Precision": g.precision.mean(),
            "Recall": g.recall.mean(), "F1": g.f1.mean(), "F1_sd": g.f1.std(ddof=1),
            "MCC": g.mcc.mean(), "ROC_AUC": g.roc_auc.mean(),
        })
        ci = add_bootstrap_cis(sub, "f1", group_cols=("model",), n_boot=args.n_boot,
                               alpha=args.alpha, rng=get_rng("cv_outer", 1))
        t = t.join(ci.set_index("model")[["f1_ci95"]].rename(columns={"f1_ci95": "F1_95CI_BCa"}))
        t["family"] = ["quantum" if m in QUANTUM else "classical" for m in t.index]
        t = t.reindex([m for m in MODEL_ORDER if m in t.index]).round(3)
        t.index.name = "Model"
        t.to_csv(out / f"table_results_{slug(ds)}.csv")
    print("Tables 5-8 written")

    # AUC sanity: fold AUCs below 0.5 for margin classifiers signal an inverted score.
    auc_chk = {}
    for m in ("SVC", "QSVC"):
        s = df[df.model == m]
        if not s.empty:
            src = s["score_source"].iloc[0] if "score_source" in s else "predict_proba"
            auc_chk[m] = {"score_source": str(src),
                          "fold_auc_below_0.5": int((s.roc_auc < 0.5).sum()),
                          "n_folds": int(len(s)),
                          "auc_minus_balacc_mean": round(float((s.roc_auc - s.balanced_accuracy).mean()), 4)}
    audit["auc_sanity"] = auc_chk

    # ------------------------------------------------------------------ #
    # 2. Table 9 -- effect of GWO vs default, full + top-k                #
    # ------------------------------------------------------------------ #
    eff = gwo_effect_table(df, "f1", alpha=args.alpha)
    eff.to_csv(out / "table_gwo_effect_full.csv", index=False)
    sig = eff[eff.significant]
    top = sig[sig.delta > 0].sort_values("delta", ascending=False).head(args.top)
    top.to_csv(out / "table_gwo_effect_top10.csv", index=False)
    audit["gwo_effect"] = {
        "n_comparisons": int(len(eff)),
        "n_improved": int((eff.delta > 0).sum()),
        "n_significant_improvements": int(((eff.delta > 0) & eff.significant).sum()),
        "n_significant_degradations": int(((eff.delta < 0) & eff.significant).sum()),
        "significant_degradations": eff[(eff.delta < 0) & eff.significant][
            ["dataset", "model", "reduction", "delta", "p_holm"]].round(4).to_dict("records"),
        "quantum_share_of_significant_improvements": (
            f"{int(sig[sig.delta > 0].model.isin(QUANTUM).sum())}/"
            f"{int((sig.delta > 0).sum())}"),
        "n_significant_nadeau_bengio_holm": int((eff.p_nb_holm < args.alpha).sum()),
        "nadeau_bengio_ratio": "n_test/n_train = 0.25 (conventional, 5-fold); Holm within dataset",
        "n_significant_improvements_nadeau_bengio": int(((eff.delta > 0) & (eff.p_nb_holm < args.alpha)).sum()),
        "quantum_n_significant_improvements_nadeau_bengio": int(((eff.delta > 0) & (eff.p_nb_holm < args.alpha)
                                                                 & eff.model.isin(QUANTUM)).sum()),
        "n_significant_improvements_nadeau_bengio_observed_ratio": int(((eff.delta > 0) & (eff.p_nb_observed_holm < args.alpha)).sum()),
        "top_rule": f"Holm-significant (within dataset) improvements, sorted by mean "
                    f"delta F1, first {args.top}",
    }
    print(f"Table 9: {len(eff)} comparisons, top {len(top)} written")

    # ------------------------------------------------------------------ #
    # 3. Table 10 -- search strategies at equal budget                    #
    # ------------------------------------------------------------------ #
    oc = read_group_files(res, "folds_optimizer_comparison.csv")
    if not oc.empty:
        oc = oc[oc.status == "ok"] if "status" in oc else oc
        red = "LDA"
        models = sorted(set(oc.model))
        # The GWO arm is taken from the main grid (identical to Tables 5-8).
        gwo = df[(df.reduction == red) & (df.optimizer == "gwo") & df.model.isin(models)]
        others = oc[oc.optimizer != "gwo"]
        comb = pd.concat([gwo, others], ignore_index=True)
        gwo_in_oc = oc[oc.optimizer == "gwo"]
        if not gwo_in_oc.empty:
            a = gwo_in_oc.groupby(["dataset", "model"]).f1.mean()
            b = gwo.groupby(["dataset", "model"]).f1.mean()
            audit["table10_gwo_arm_max_abs_diff_vs_main"] = round(float((a - b).abs().max()), 4)
        piv = comb.groupby(["dataset", "model", "optimizer"]).f1.mean().unstack()
        piv = piv.reindex(columns=[c for c in ("gwo", "pso", "random") if c in piv.columns])
        if {"gwo", "random"}.issubset(piv.columns):
            piv["gwo_minus_random"] = piv["gwo"] - piv["random"]
        piv = piv.reindex([(d, m) for d in datasets for m in models if (d, m) in piv.index])
        piv.round(3).to_csv(out / "table_optimizer_comparison.csv")

        rows = []
        for ds in datasets:
            for m in models:
                s = comb[(comb.dataset == ds) & (comb.model == m)]
                if s.empty:
                    continue
                w = s.pivot_table(index="fold", columns="optimizer", values="f1")
                paired_ok = None
                if "test_hash" in s:
                    paired_ok = bool((s.groupby("fold").test_hash.nunique() <= 1).all())
                for other in ("pso", "random"):
                    if {"gwo", other}.issubset(w.columns):
                        ww = w[["gwo", other]].dropna()
                        x, y = ww.gwo.to_numpy(), ww[other].to_numpy()
                        p = 1.0 if np.allclose(x, y) else stats.wilcoxon(
                            x, y, zero_method="pratt").pvalue
                        rows.append({"dataset": ds, "model": m, "comparison": f"gwo vs {other}",
                                     "mean_diff": x.mean() - y.mean(), "p_raw": p,
                                     "cliffs_delta": cliffs_delta(x, y)[0],
                                     "folds_verified_identical": paired_ok})
        st = pd.DataFrame(rows)
        if not st.empty:
            for ds, sub in st.groupby("dataset"):
                st.loc[sub.index, "p_holm"], st.loc[sub.index, "significant"] = \
                    holm_bonferroni(sub.p_raw.to_numpy(), args.alpha)
            st.round(4).to_csv(out / "stats_optimizer_comparison.csv", index=False)
            audit["table10_n_significant"] = int(st.significant.astype(bool).sum())
        print("Table 10 written")

    # ------------------------------------------------------------------ #
    # 4. Reduction, ablation, cost                                        #
    # ------------------------------------------------------------------ #
    df.groupby(["dataset", "reduction"])[["f1", "roc_auc"]].mean().unstack().round(3) \
        .to_csv(out / "table_reduction.csv")
    ab = read_group_files(res, "folds_imbalance_ablation.csv")
    if not ab.empty:
        summarise(ab, metrics=("f1", "recall", "precision", "balanced_accuracy", "mcc"),
                  by=("dataset", "model", "balance")).to_csv(out / "table_imbalance_ablation.csv",
                                                             index=False)
    G = df[df.optimizer == "gwo"]
    cost = pd.DataFrame({
        "search_time_s": G.groupby("model").search_time_s.mean(),
        "fit_time_s": df.groupby("model").fit_time_s.mean(),
        "family": [("quantum" if m in QUANTUM else "classical")
                   for m in G.groupby("model").search_time_s.mean().index],
    }).sort_values("search_time_s", ascending=False).round(2)
    cost.to_csv(out / "table_cost.csv")

    # GWO search statistics (Section 4.3)
    if "convergence" in G and len(G):
        conv = G.convergence.map(lambda v: v if isinstance(v, list) else None).dropna()
        gain = conv.map(lambda v: v[-1] - v[0] if len(v) else np.nan)
        fam = G.loc[conv.index, "family"]
        audit["gwo_search"] = {
            "n_runs": int(len(G)),
            "stopped_early_frac": round(float(G.stopped_early.astype(str).eq("True").mean()), 4),
            "mean_evaluations": round(float(G.n_evaluations.mean()), 2),
            "mean_iterations": round(float(conv.map(len).mean()), 2),
            "iterative_gain_mean": round(float(gain.mean()), 4),
            "iterative_gain_median": round(float(gain.median()), 4),
            "iterative_gain_zero_frac": round(float((gain <= 1e-12).mean()), 4),
            "iterative_gain_quantum": round(float(gain[fam == "quantum"].mean()), 4),
            "iterative_gain_classical": round(float(gain[fam == "classical"].mean()), 4),
        }

    # ------------------------------------------------------------------ #
    # 5. Friedman shortlist + pairwise vs best                            #
    # ------------------------------------------------------------------ #
    fr = {}
    for ds in datasets:
        s = main_sel[main_sel.dataset == ds]
        if s.empty:
            continue
        top_c = s[~s.model.isin(QUANTUM)].groupby("model").f1.mean().nlargest(3).index.tolist()
        w = s[s.model.isin(QUANTUM + top_c)].pivot_table(index="fold", columns="model",
                                                         values="f1").dropna()
        k, n = w.shape[1], w.shape[0]
        if k >= 3 and n >= 2:
            chi2, p = stats.friedmanchisquare(*[w[c].values for c in w.columns])
            cd = Q_ALPHA.get(k, 3.164) * np.sqrt(k * (k + 1) / (6.0 * n))
            r = w.rank(axis=1, ascending=False).mean().sort_values().rename("mean_rank")
            r.to_frame().to_csv(out / f"stats_friedman_shortlist_{slug(ds)}.csv")
            fr[ds] = {"chi2": round(float(chi2), 3), "p": float(p), "k": k, "n": n,
                      "CD": round(float(cd), 3),
                      "within_CD_of_best": int((r - r.iloc[0] <= cd).sum())}
        sd = df[df.dataset == ds]
        best = summ[summ.dataset == ds].iloc[0]
        base = " | ".join(map(str, (best.model, best.reduction, best.optimizer)))
        pw = paired_comparison(sd, "f1", alpha=args.alpha, baseline=base)
        pw.to_csv(out / f"stats_pairwise_{slug(ds)}.csv", index=False)
    audit["friedman_shortlist"] = fr

    (out / "audit.json").write_text(json.dumps(audit, indent=2, default=str))
    print(json.dumps({k: audit[k] for k in ("pairing", "auc_sanity", "gwo_effect")
                      if k in audit}, indent=2, default=str))
    print(f"\nTables -> {portable(out)}")


if __name__ == "__main__":
    main()
