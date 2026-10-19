"""Retrospective evaluation of ranking methods against simple baselines.

Ground truth (weak, imperfect): molecules that Open Targets lists as drugs or
clinical candidates *for the selected condition*. A good prioritisation method
should rank them above other measured compounds. This is retrospective
recovery, not prospective validation.

Leakage control: the ``clinical_maturity`` component (ChEMBL max phase) is
strongly correlated with being a clinical candidate, so the evaluated composite
EXCLUDES it. The full composite is reported only as a flagged reference.
We also report a "publication count" baseline: if the composite cannot beat
mere popularity, its apparent performance reflects research attention, not
biology.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .ranking import compute_components, normalise_weights, score

MIN_POSITIVES = 3


def _scores_for(c: pd.DataFrame, method: str, rng: np.random.Generator) -> np.ndarray:
    if method == "composite (no clinical phase)":
        w = normalise_weights({"target_association": 0.30, "potency": 0.25, "evidence_quality": 0.20,
                               "clinical_maturity": 0.0, "drug_likeness": 0.10})
        return score(c, w, n_draws=20).set_index("molecule_chembl_id").loc[c["molecule_chembl_id"], "score"].to_numpy()
    if method == "composite incl. clinical phase [LEAKY]":
        return score(c, None, n_draws=20).set_index("molecule_chembl_id").loc[c["molecule_chembl_id"], "score"].to_numpy()
    if method == "potency only":
        return c["median_pchembl"].fillna(0).to_numpy()
    if method == "target association only":
        return c["association_score"].fillna(0).to_numpy() + 1e-6 * c["median_pchembl"].fillna(0).to_numpy()
    if method == "publication count (popularity)":
        return c["n_documents"].fillna(0).to_numpy(dtype=float)
    if method == "drug-likeness (QED) only":
        return c["qed"].fillna(0).to_numpy(dtype=float)
    if method == "random":
        return rng.random(len(c))
    raise ValueError(method)


METHODS = ["composite (no clinical phase)", "potency only", "target association only",
           "publication count (popularity)", "drug-likeness (QED) only", "random",
           "composite incl. clinical phase [LEAKY]"]


def precision_at_k(y: np.ndarray, s: np.ndarray, k: int) -> float:
    k = min(k, len(y))
    idx = np.argsort(-s, kind="stable")[:k]
    return float(y[idx].mean()) if k else float("nan")


def evaluate_rankings(candidates: pd.DataFrame, clinical: pd.DataFrame, k: int = 20,
                      n_boot: int = 200, seed: int = 0) -> dict:
    if candidates.empty:
        return {"summary": "No candidates to evaluate.", "table": pd.DataFrame(), "n_pos": 0}
    c = candidates if "c_potency" in candidates else compute_components(candidates)
    pos_ids = set(clinical["chembl_id"]) if not clinical.empty and "chembl_id" in clinical else set()
    y = c["molecule_chembl_id"].isin(pos_ids).to_numpy().astype(int)
    n_pos, n = int(y.sum()), len(y)
    if n_pos < MIN_POSITIVES or n - n_pos < MIN_POSITIVES:
        return {"summary": (f"Insufficient ground truth: {n_pos} of {n} candidates are known clinical candidates "
                            f"for this condition (need >= {MIN_POSITIVES}). Retrospective evaluation is not "
                            "meaningful here - this is itself an honest negative result, not evidence the "
                            "ranking works or fails."),
                "table": pd.DataFrame(), "n_pos": n_pos}

    rng = np.random.default_rng(seed)
    rows = []
    for m in METHODS:
        s = _scores_for(c, m, rng)
        boot = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            if y[idx].sum() == 0 or y[idx].sum() == n:
                continue
            boot.append(average_precision_score(y[idx], s[idx]))
        rows.append({
            "method": m,
            "average_precision": round(average_precision_score(y, s), 3),
            "AP_95CI": f"{np.percentile(boot, 2.5):.3f}-{np.percentile(boot, 97.5):.3f}" if boot else "n/a",
            "roc_auc": round(roc_auc_score(y, s), 3),
            f"precision@{k}": round(precision_at_k(y, s, k), 3),
            f"enrichment@{k}": round(precision_at_k(y, s, k) / (n_pos / n), 2),
        })
    table = pd.DataFrame(rows)

    # permutation test: composite vs random ordering
    comp_ap = table.loc[table.method == METHODS[0], "average_precision"].item()
    s_comp = _scores_for(c, METHODS[0], rng)
    perm = [average_precision_score(rng.permutation(y), s_comp) for _ in range(300)]
    p_val = (1 + sum(a >= comp_ap for a in perm)) / (1 + len(perm))
    pop_ap = table.loc[table.method == "publication count (popularity)", "average_precision"].item()
    verdict = ("The composite (without clinical phase) beats the popularity baseline"
               if comp_ap > pop_ap else
               "NEGATIVE RESULT: the composite does NOT beat the popularity baseline - its apparent "
               "performance may reflect research attention rather than biology")
    summary = (f"{n_pos} known clinical candidates among {n} measured compounds (prevalence {n_pos / n:.1%}). "
               f"Composite AP = {comp_ap:.3f} vs random expectation {n_pos / n:.3f} "
               f"(permutation p = {p_val:.3f}). {verdict}. "
               "Caveat: clinical-candidate status is a weak, biased proxy for therapeutic value.")
    return {"summary": summary, "table": table, "n_pos": n_pos, "p_value": p_val}
