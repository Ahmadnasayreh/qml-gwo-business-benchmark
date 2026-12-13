"""
run_experiments.py
==================
Runs all experiments of one configuration file and writes fold-level results
to ``<results_dir>/notebook_<G>/`` (G = dataset group A or B).

    python scripts/run_experiments.py --config configs/full.yaml
    python scripts/run_experiments.py --config configs/full.yaml --group A --stages main
    python scripts/run_experiments.py --config configs/smoke.yaml        # synthetic, minutes

Stages (any subset, in this order):
    main          10 models x {PCA, LDA} x {default, GWO}, nested CV  -> folds_all.csv
    optimizers    GWO vs PSO vs Random Search (LDA)                     -> folds_optimizer_comparison.csv
    ablation      undersample vs SMOTE vs none (LDA, default)           -> folds_imbalance_ablation.csv
    barren        gradient-variance scan                               -> barren_plateau_scan.csv
    trajectories  Adam vs SPSA vs COBYLA on one circuit                -> optimizer_trajectories.csv
    shap          KernelSHAP on the median-F1 fold's configuration     -> shap_importance_<key>.csv

Consistency
-----------
* One list of outer splits per dataset is shared by every stage; each fold row
  carries ``test_hash`` and the splits are written to ``splits_<key>.json``.
* The GWO arm of the optimizer comparison and the undersample arm of the
  imbalance ablation are taken from the main grid (same folds, same fits).
* Every (dataset, model, reduction, optimizer) cell is checkpointed; re-running
  resumes. Delete ``checkpoints*/`` to force a clean run.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import time
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from qmlgwo.config import (ExperimentConfig, environment_manifest, get_rng,  # noqa: E402
                           get_seed, load_config, seed_everything)
from qmlgwo.data import (build_pipeline, dataset_summary, default_specs,  # noqa: E402
                         load_dataset, synthetic_dataset, DatasetSpec)
from qmlgwo.evaluate import (build_registry, load_folds, make_outer_splits,  # noqa: E402
                             nested_cv, fold_hash)
from qmlgwo.optim import GreyWolfOptimizer  # noqa: E402
from qmlgwo import __version__  # noqa: E402

ALL_STAGES = ("main", "optimizers", "ablation", "barren", "trajectories", "shap")


# --------------------------------------------------------------------------- #
# helpers                                                                      #
# --------------------------------------------------------------------------- #

def log(msg: str) -> None:
    print(msg, flush=True)


def portable(path) -> str:
    """Path relative to the repository root, or the bare name for external paths."""
    p = Path(path)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.name if p.is_absolute() else p.as_posix()


def load_data(run: dict, keys: list[str]) -> tuple[dict, dict]:
    """Return ``{key: (X, y)}`` and ``{key: DatasetSpec}``."""
    data, specs = {}, {}
    if run.get("synthetic"):
        syn = run["synthetic"]
        for i, k in enumerate(keys):
            X, y = synthetic_dataset(n=int(syn.get("n", 300)),
                                     pos_rate=float(syn.get("pos_rate", 0.3)),
                                     seed=1000 + i)
            data[k] = (X, y)
            specs[k] = DatasetSpec(key=k, display_name=k.replace("_", " ").title(),
                                   path="<synthetic>", target="target",
                                   source="synthetic (smoke test only)")
        return data, specs
    all_specs = default_specs(run.get("data_root", "data"))
    for k in keys:
        specs[k] = all_specs[k]
        data[k] = load_dataset(specs[k])
    return data, specs


def run_cell(fpath: Path, fn, restore: pd.DataFrame | None = None) -> pd.DataFrame:
    """Checkpointed execution of one grid cell."""
    if fpath.exists():
        log(f"  [skip] {fpath.stem}")
        return load_folds(fpath)
    if restore is not None:
        restore.to_csv(fpath, index=False)
        log(f"  [main grid] {fpath.stem}")
        return restore
    t0 = time.perf_counter()
    d = fn()
    d.to_csv(fpath, index=False)
    auc = d.roc_auc.mean() if "roc_auc" in d else float("nan")
    log(f"  [ok]   {fpath.stem:<52s} F1={d.f1.mean():.3f} AUC={auc:.3f} "
        f"({(time.perf_counter() - t0) / 60:.1f} min)")
    return d


# --------------------------------------------------------------------------- #
# stages                                                                       #
# --------------------------------------------------------------------------- #

def stage_main(cfg, run, data, specs, splits, registry, res: Path) -> pd.DataFrame:
    ckpt = res / "checkpoints"; ckpt.mkdir(exist_ok=True)
    models = [m for m in run["models"] if m in registry]
    missing = sorted(set(run["models"]) - set(models))
    if missing:
        log(f"  WARNING: models not available (missing dependency?): {missing}")
    reductions = [tuple(r) for r in run["reductions"]]
    optimizers = [None if o in (None, "default") else o for o in run["optimizers"]]
    per_ds = {}
    for k, (X, y) in data.items():
        name = specs[k].display_name
        log(f"\n=== main grid: {name} ({len(y)} rows, {int(y.sum())} positive) ===")
        parts = []
        for reduction, n_comp in reductions:
            for opt in optimizers:
                for m in models:
                    spec = registry[m]
                    if opt is not None and spec.space is None:
                        continue
                    tag = f"{k}__{m}__{reduction}__{opt or 'default'}"

                    def fn(spec=spec, reduction=reduction, n_comp=n_comp, opt=opt):
                        d = nested_cv(X, y, spec, cfg, reduction=reduction,
                                      n_components=n_comp, optimizer=opt,
                                      n_jobs=cfg.n_jobs, verbose=False, splits=splits[k])
                        d["dataset"] = name
                        return d
                    parts.append(run_cell(ckpt / f"{tag}.csv", fn))
        df = pd.concat(parts, ignore_index=True)
        df.to_csv(res / f"folds_{k}.csv", index=False)
        per_ds[k] = df
        log(f"  {name}: {len(df)} fold rows, failures = {(df.status != 'ok').sum()}")
    all_df = pd.concat(per_ds.values(), ignore_index=True)
    all_df.to_csv(res / "folds_all.csv", index=False)
    return all_df


def stage_optimizers(cfg, run, data, specs, splits, registry, res, main_df) -> pd.DataFrame:
    oc = run.get("optimizer_comparison", {})
    models = [m for m in oc.get("models", ["VQC", "QSVC"]) if m in registry]
    red = oc.get("reduction", "lda")
    n_comp = cfg.lda_components if red == "lda" else cfg.pca_components
    ckpt = res / "checkpoints_optimizers"; ckpt.mkdir(exist_ok=True)
    frames = []
    for k, (X, y) in data.items():
        name = specs[k].display_name
        log(f"\n=== optimizer comparison: {name} ===")
        for opt in oc.get("optimizers", ["gwo", "pso", "random"]):
            for m in models:
                restore = None
                if opt == "gwo" and main_df is not None:
                    # Same folds, seeds and fits as the main grid: take the GWO arm from it.
                    restore = main_df[(main_df.dataset == name) & (main_df.model == m)
                                      & (main_df.reduction == red.upper())
                                      & (main_df.optimizer == "gwo")].copy()
                    if len(restore) != len(splits[k]):
                        restore = None

                def fn(m=m, opt=opt):
                    d = nested_cv(X, y, registry[m], cfg, reduction=red, n_components=n_comp,
                                  optimizer=opt, n_jobs=cfg.n_jobs, verbose=False,
                                  splits=splits[k])
                    d["dataset"] = name
                    return d
                frames.append(run_cell(ckpt / f"{k}__{m}__{opt}.csv", fn, restore))
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(res / "folds_optimizer_comparison.csv", index=False)
    return out


def stage_ablation(cfg, run, data, specs, splits, res, main_df) -> pd.DataFrame:
    ab = run.get("imbalance_ablation", {})
    ckpt = res / "checkpoints_ablation"; ckpt.mkdir(exist_ok=True)
    frames = []
    for strategy in ab.get("strategies", ["undersample", "smote", "none"]):
        cfg_s = ExperimentConfig(**{**cfg.to_dict(), "balance_strategy": strategy})
        reg_s = build_registry(cfg_s)
        for k, (X, y) in data.items():
            name = specs[k].display_name
            for m in ab.get("models", ["VQC", "QSVC", "RandomForest"]):
                if m not in reg_s:
                    continue
                restore = None
                if strategy == cfg.balance_strategy and main_df is not None:
                    restore = main_df[(main_df.dataset == name) & (main_df.model == m)
                                      & (main_df.reduction == "LDA")
                                      & (main_df.optimizer == "default")].copy()
                    if len(restore) != len(splits[k]):
                        restore = None
                    else:
                        restore["balance"] = strategy

                def fn(m=m, cfg_s=cfg_s, reg_s=reg_s, strategy=strategy):
                    d = nested_cv(X, y, reg_s[m], cfg_s, reduction="lda",
                                  n_components=cfg_s.lda_components, optimizer=None,
                                  n_jobs=cfg_s.n_jobs, verbose=False, splits=splits[k])
                    d["balance"] = strategy
                    d["dataset"] = name
                    return d
                frames.append(run_cell(ckpt / f"{k}__{m}__{strategy}.csv", fn, restore))
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(res / "folds_imbalance_ablation.csv", index=False)
    return out


def stage_barren(run, res) -> None:
    from qmlgwo.diagnostics import fit_decay, gradient_variance_scan
    bp = run.get("barren_plateau", {})
    path = res / "barren_plateau_scan.csv"
    if path.exists():
        log(f"  [skip] {path.name}")
        scan = pd.read_csv(path)
    else:
        scan = gradient_variance_scan(qubit_range=tuple(bp.get("qubits", (2, 3, 4, 5, 6, 7, 8))),
                                      depth_range=tuple(bp.get("depths", (1, 2, 4, 6))),
                                      n_samples=int(bp.get("n_samples", 200)),
                                      feature_map=bp.get("feature_map", "zz"),
                                      diff_method=bp.get("diff_method", "parameter-shift"),
                                      verbose=True)
        scan.to_csv(path, index=False)
    fit_decay(scan).to_csv(res / "barren_plateau_fits.csv", index=False)


def stage_trajectories(cfg, run, data, res, group: str) -> None:
    from qmlgwo.diagnostics import optimizer_trajectories, summarise_trajectories
    tr = run.get("trajectories", {})
    path = res / f"optimizer_trajectories_{group}.csv"
    if path.exists():
        log(f"  [skip] {path.name}")
        traj = pd.read_csv(path)
    else:
        k0 = next(iter(data))
        X0, y0 = data[k0]
        prep, _ = build_pipeline(X0, "passthrough", reduction="pca",
                                 n_components=cfg.pca_components, balance="none",
                                 angle_encode=True, seed=cfg.master_seed)
        Xt = np.asarray(prep.fit_transform(X0, y0), dtype=float)
        yt = np.asarray(y0)
        rng = get_rng("resampling", 0, cfg.master_seed)
        n_per = min(int(tr.get("n_per_class", 200)), int(np.bincount(yt).min()))
        idx = np.concatenate([rng.choice(np.flatnonzero(yt == c), n_per, replace=False)
                              for c in (0, 1)])
        rng.shuffle(idx)
        traj = optimizer_trajectories(Xt[idx], yt[idx], n_layers=int(tr.get("n_layers", 3)),
                                      n_epochs=cfg.n_epochs, learning_rate=cfg.learning_rate,
                                      feature_map=tr.get("feature_map", "angle"),
                                      seed=cfg.master_seed, max_qubits=cfg.max_qubits)
        traj.to_csv(path, index=False)
    # file name read by make_paper_figures.py
    traj.to_csv(res / "optimizer_trajectories.csv", index=False)
    summarise_trajectories(traj).to_csv(res / "table_optimizer_trajectories.csv", index=False)


def stage_shap(cfg, run, data, specs, registry, res, figdir, main_df) -> None:
    import shap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sh = run.get("shap", {})
    model = sh.get("model", "VQC")
    for k, (X, y) in data.items():
        name = specs[k].display_name
        stem = figdir / f"Figure_4_shap_summary_{k}"
        if (res / f"shap_importance_{k}.csv").exists() and Path(f"{stem}.png").exists():
            log(f"  [skip] shap {k}")
            continue
        sel = main_df[(main_df.dataset == name) & (main_df.model == model)
                      & (main_df.reduction == "LDA") & (main_df.optimizer == "gwo")]
        row = sel.iloc[(sel.f1 - sel.f1.median()).abs().argsort().iloc[0]]
        params = row.best_params if isinstance(row.best_params, dict) else ast.literal_eval(str(row.best_params))
        log(f"  SHAP {name}: fold {int(row.fold)} (F1={row.f1:.3f}) -> {params}")
        pipe, _ = build_pipeline(X, registry[model].make(params, seed=cfg.master_seed),
                                 reduction="lda", n_components=cfg.lda_components,
                                 balance=cfg.balance_strategy, angle_encode=True,
                                 seed=cfg.master_seed)
        rng = get_rng("shap", 0, cfg.master_seed)
        fit_idx = rng.choice(len(X), min(len(X), cfg.max_train_samples), replace=False)
        pipe.fit(X.iloc[fit_idx], y[fit_idx])
        bg = X.iloc[rng.choice(len(X), int(sh.get("n_background", 40)), replace=False)]
        ex = X.iloc[rng.choice(len(X), int(sh.get("n_explain", 80)), replace=False)]
        # KernelExplainer passes numeric arrays; restore column names and dtypes.
        cols = X.columns

        def f(a):
            return pipe.predict_proba(pd.DataFrame(a, columns=cols).astype(X.dtypes.to_dict()))[:, 1]
        # KernelSHAP samples coalitions from the global NumPy RNG; seed it per
        # dataset so that the result is independent of run order.
        np.random.seed(get_seed("shap", 1 + zlib.crc32(k.encode())))
        sv = shap.KernelExplainer(f, bg, silent=True).shap_values(
            ex, nsamples=int(sh.get("n_coalitions", 300)), silent=True)
        with plt.rc_context({"figure.constrained_layout.use": False}):
            plt.figure(figsize=(7.5, 5.0))
            shap.summary_plot(sv, ex, show=False, plot_size=None)
            plt.title(f"SHAP — {model}, {name}", fontsize=11)
            plt.savefig(f"{stem}.png", dpi=600, bbox_inches="tight")
            plt.savefig(f"{stem}.pdf", bbox_inches="tight")
            plt.close()
        imp = pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values(ascending=False)
        imp.to_csv(res / f"shap_importance_{k}.csv", header=["mean_abs_shap"])


# --------------------------------------------------------------------------- #
# driver                                                                       #
# --------------------------------------------------------------------------- #

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--group", default="all", help="A, B, or all (default)")
    ap.add_argument("--stages", default=None, help="comma list; default = config 'stages'")
    ap.add_argument("--n-jobs", type=int, default=None, help="override protocol.n_jobs")
    args = ap.parse_args()

    cfg, run = load_config(args.config)
    if args.n_jobs is not None:
        cfg.n_jobs = args.n_jobs
    stages = (args.stages.split(",") if args.stages else run.get("stages", list(ALL_STAGES)))
    bad = set(stages) - set(ALL_STAGES)
    if bad:
        raise SystemExit(f"unknown stages {sorted(bad)}; choose from {ALL_STAGES}")
    groups = run["groups"] if args.group == "all" else {args.group: run["groups"][args.group]}

    seed_everything(cfg.master_seed)
    res_root = ROOT / run.get("results_dir", f"results/{run.get('run_name', 'run')}")
    fig_root = ROOT / run.get("figures_dir", f"figures/{run.get('run_name', 'run')}")
    res_root.mkdir(parents=True, exist_ok=True)

    ds_rows = []
    for g, keys in run["groups"].items():
        if run.get("synthetic"):
            ds_rows += [[g, k, k.replace("_", " ").title()] for k in keys]
        else:
            sp = default_specs(run.get("data_root", "data"))
            ds_rows += [[g, k, sp[k].display_name] for k in keys]
    (res_root / "datasets.json").write_text(json.dumps(ds_rows, indent=1))

    registry = build_registry(cfg)
    t_all = time.perf_counter()
    for g, keys in groups.items():
        res = res_root / f"notebook_{g}"; res.mkdir(parents=True, exist_ok=True)
        figdir = fig_root / f"notebook_{g}"; figdir.mkdir(parents=True, exist_ok=True)
        cfg.save(res / "config_and_environment.json")
        log(f"\n################ group {g}: {keys} | stages: {stages}")

        data, specs = load_data(run, keys)
        pd.DataFrame([{**dataset_summary(pd.DataFrame(X), pd.Series(y), specs[k]),
                       "After undersampling": 2 * int(min(y.sum(), len(y) - y.sum()))}
                      for k, (X, y) in data.items()]).to_csv(res / "table_datasets.csv", index=False)

        # One set of outer folds per dataset, persisted for audit.
        splits = {k: make_outer_splits(y, cfg) for k, (X, y) in data.items()}
        for k, sp in splits.items():
            (res / f"splits_{k}.json").write_text(json.dumps(
                {"master_seed": cfg.master_seed, "n_rows": int(len(data[k][1])),
                 "folds": [{"fold": i, "test_hash": fold_hash(te), "test_idx": te.tolist()}
                           for i, (_, te) in enumerate(sp)]}))

        # GWO settings and search-space tables (paper Tables 3-4)
        GreyWolfOptimizer(registry["VQC"].space, cfg.gwo_n_wolves, cfg.gwo_n_iterations,
                          cfg.gwo_a_initial, cfg.gwo_patience, cfg.gwo_tol,
                          rng=get_rng("gwo", 0, cfg.master_seed)).describe() \
            .to_csv(res / "table_gwo_settings.csv", index=False)
        pd.concat([s.space.to_frame().assign(Model=n) for n, s in registry.items()
                   if s.space is not None], ignore_index=True) \
            .to_csv(res / "table_search_space.csv", index=False)

        main_df = None
        if "main" in stages:
            main_df = stage_main(cfg, run, data, specs, splits, registry, res)
        elif (res / "folds_all.csv").exists():
            main_df = load_folds(res / "folds_all.csv")
        if "optimizers" in stages:
            stage_optimizers(cfg, run, data, specs, splits, registry, res, main_df)
        if "ablation" in stages:
            stage_ablation(cfg, run, data, specs, splits, res, main_df)
        if "barren" in stages:
            log("\n=== barren-plateau scan ===")
            stage_barren(run, res)
        if "trajectories" in stages:
            log("\n=== circuit-optimizer trajectories ===")
            stage_trajectories(cfg, run, data, res, g)
        if "shap" in stages:
            if main_df is None:
                log("  shap: needs the main grid first -- skipped")
            else:
                log("\n=== SHAP ===")
                stage_shap(cfg, run, data, specs, registry, res, figdir, main_df)

        manifest = {"group": g, "datasets": [specs[k].display_name for k in keys],
                    "config_file": portable(args.config), "config": cfg.to_dict(),
                    "run": {k: (portable(v) if k == "data_root" else v)
                            for k, v in run.items() if k != "groups"},
                    "environment": environment_manifest(),
                    "code_version": __version__, "stages": stages,
                    "files": sorted(p.name for p in res.glob("*") if p.is_file())}
        (res / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, default=str))

    log(f"\nDone in {(time.perf_counter() - t_all) / 60:.1f} min -> {portable(res_root)}")


if __name__ == "__main__":
    main()
