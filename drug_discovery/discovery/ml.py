"""Leakage-aware QSAR baseline: predicts pChEMBL for one target from Morgan fingerprints.

Everything produced here is a COMPUTATIONAL PREDICTION. Predictions are never
merged into measured-activity columns and are not used by the default ranking.

Leakage safeguards
1. Measurements are aggregated to one median value per molecule *before*
   splitting, so the same molecule can never appear in train and test.
2. Evaluation uses scaffold-grouped cross-validation (Bemis-Murcko), so test
   chemotypes are unseen during training. A random-split CV is reported next to
   it only to show how optimistic random splits are.
3. The model is compared with two baselines: predicting the training mean, and
   1-nearest-neighbour (Tanimoto) lookup. If it does not beat them, we say so.
4. Applicability domain: predictions for molecules whose nearest training
   neighbour has Tanimoto < 0.35 are marked out-of-domain.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold

from .chemistry import RDKIT_AVAILABLE, fingerprint_matrix, murcko_scaffold

log = logging.getLogger("discovery.ml")
MIN_MOLECULES = 40
AD_THRESHOLD = 0.35


def _tanimoto_max(train: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each query row: (max Tanimoto to train, index of nearest train row)."""
    a = query.astype(np.float32)
    b = train.astype(np.float32)
    inter = a @ b.T
    union = a.sum(1)[:, None] + b.sum(1)[None, :] - inter
    sim = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    return sim.max(1), sim.argmax(1)


def _metrics(y, p) -> dict:
    rho = spearmanr(y, p).statistic if len(set(np.round(p, 6))) > 1 else np.nan
    return {"rmse": float(np.sqrt(mean_squared_error(y, p))), "r2": float(r2_score(y, p)),
            "spearman": float(rho) if rho == rho else float("nan")}


def prepare_dataset(activities: pd.DataFrame, target_symbol: str) -> pd.DataFrame:
    a = activities[activities["target_symbol"] == target_symbol]
    d = (a.groupby("molecule_chembl_id")
          .agg(smiles=("canonical_smiles", "first"), y=("pchembl_value", "median"))
          .reset_index())
    d["scaffold"] = d["smiles"].map(murcko_scaffold)
    # acyclic molecules have an empty scaffold: give each its own group
    empty = d["scaffold"] == ""
    d.loc[empty, "scaffold"] = "acyclic_" + d.loc[empty, "molecule_chembl_id"]
    return d


def _cv(X, y, splitter, groups=None, seed=0) -> dict:
    preds = {"random_forest": np.zeros_like(y), "mean_baseline": np.zeros_like(y), "1nn_baseline": np.zeros_like(y)}
    for tr, te in splitter.split(X, y, groups):
        rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=seed)
        rf.fit(X[tr], y[tr])
        preds["random_forest"][te] = rf.predict(X[te])
        preds["mean_baseline"][te] = y[tr].mean()
        _, nn = _tanimoto_max(X[tr], X[te])
        preds["1nn_baseline"][te] = y[tr][nn]
    return {k: _metrics(y, v) for k, v in preds.items()}


def evaluate_and_predict(activities: pd.DataFrame, target_symbol: str, query: pd.DataFrame | None = None,
                         seed: int = 0) -> dict:
    """Cross-validate a QSAR model for one target and optionally predict for query molecules.

    ``query`` needs columns molecule_chembl_id, smiles.
    """
    if not RDKIT_AVAILABLE:
        return {"ok": False, "message": "RDKit not installed."}
    d = prepare_dataset(activities, target_symbol)
    if len(d) < MIN_MOLECULES:
        return {"ok": False, "message": f"Only {len(d)} unique molecules with measurements for {target_symbol}; "
                                        f"need >= {MIN_MOLECULES} for a meaningful model."}
    X = fingerprint_matrix(d["smiles"].tolist())
    y = d["y"].to_numpy(dtype=float)
    n_groups = d["scaffold"].nunique()
    folds = min(5, n_groups)
    if folds < 3:
        return {"ok": False, "message": f"Only {n_groups} distinct scaffolds: scaffold split impossible."}
    scaffold_cv = _cv(X, y, GroupKFold(n_splits=folds), d["scaffold"].to_numpy(), seed)
    random_cv = _cv(X, y, KFold(n_splits=5, shuffle=True, random_state=seed), None, seed)

    rows = []
    for split, res in [("scaffold split (primary)", scaffold_cv), ("random split (optimistic)", random_cv)]:
        for model, m in res.items():
            rows.append({"split": split, "model": model, **{k: round(v, 3) for k, v in m.items()}})
    table = pd.DataFrame(rows)
    rf, mean_b, nn_b = (scaffold_cv[k]["rmse"] for k in ("random_forest", "mean_baseline", "1nn_baseline"))
    beats = rf < mean_b and rf < nn_b
    verdict = (f"On unseen scaffolds the random forest (RMSE {rf:.2f}) "
               + ("beats both baselines" if beats else "does NOT beat both baselines")
               + f" (mean {mean_b:.2f}, 1-NN {nn_b:.2f}).")
    out = {"ok": True, "n_molecules": len(d), "n_scaffolds": n_groups, "table": table,
           "beats_baselines": beats, "message": verdict}

    if query is not None and not query.empty:
        model = RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed)
        model.fit(X, y)
        q = query.dropna(subset=["smiles"]).copy()
        Xq = fingerprint_matrix(q["smiles"].tolist())
        tree_preds = np.stack([t.predict(Xq) for t in model.estimators_])
        sim, _ = _tanimoto_max(X, Xq)
        q["predicted_pchembl"] = tree_preds.mean(0).round(2)
        q["prediction_sd_trees"] = tree_preds.std(0).round(2)
        q["nearest_train_tanimoto"] = sim.round(2)
        q["in_domain"] = sim >= AD_THRESHOLD
        q["label"] = "COMPUTATIONAL PREDICTION - not a measurement"
        out["predictions"] = q
    return out
