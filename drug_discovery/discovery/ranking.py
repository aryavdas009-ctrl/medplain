"""Transparent, evidence-based candidate ranking with uncertainty.

Score = sum_k w_k * c_k, where each component c_k is in [0, 1]:

c_target_association  Open Targets association score of the compound's best
                      disease target, divided by the maximum among the
                      examined targets (relative within one analysis).
c_potency             Median measured pChEMBL against that target, linearly
                      mapped 5 -> 0 (10 uM) ... 9 -> 1 (1 nM). MEASURED.
c_evidence_quality    0.5 * replication (independent publications, saturating
                      at 5) + 0.3 * consistency (1 - SD/1.5 log units; single
                      measurement = 0.5 "unknown") + 0.2 * corroboration
                      (an independent BindingDB record for the same target).
c_clinical_maturity   ChEMBL max development phase / 4 for ANY indication.
                      Rewards existing human safety data (repurposing); set its
                      weight to 0 to search for novel chemical matter.
c_drug_likeness       RDKit QED, halved if PAINS alerts are present. COMPUTED.

Missing components contribute 0 to the point estimate (conservative) and are
sampled from U(0, 1) in the Monte-Carlo uncertainty analysis, so missing data
widens a candidate's interval rather than silently helping or hurting it.

Uncertainty (Monte Carlo, default 300 draws):
* potency is re-sampled from N(median, se) where se = SD/sqrt(n) for n >= 2 or
  an assumed 0.6 log units for single measurements (inter-laboratory variation
  of public IC50 data; Kalliokoski et al., PLoS ONE 2013, doi:10.1371/journal.pone.0061007);
* weights are perturbed with a Dirichlet(50 * w) draw (sensitivity to the
  analyst's subjective weighting).
The 5th-95th percentile of score and rank across draws is reported.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COMPONENTS = ["target_association", "potency", "evidence_quality", "clinical_maturity", "drug_likeness"]
COMPONENT_LABELS = {
    "target_association": "Target-disease association (Open Targets)",
    "potency": "Measured potency (ChEMBL pChEMBL)",
    "evidence_quality": "Evidence quality (replication, consistency, corroboration)",
    "clinical_maturity": "Clinical maturity (ChEMBL max phase)",
    "drug_likeness": "Drug-likeness (RDKit QED, computed)",
}
DEFAULT_WEIGHTS = {"target_association": 0.30, "potency": 0.25, "evidence_quality": 0.20,
                   "clinical_maturity": 0.15, "drug_likeness": 0.10}
SINGLE_MEASUREMENT_SD = 0.6


def normalise_weights(weights: dict[str, float] | None) -> dict[str, float]:
    w = {k: max(0.0, float((weights or DEFAULT_WEIGHTS).get(k, 0.0))) for k in COMPONENTS}
    total = sum(w.values())
    if total <= 0:
        raise ValueError("At least one ranking weight must be positive")
    return {k: v / total for k, v in w.items()}


def potency_component(pchembl: pd.Series | np.ndarray) -> np.ndarray:
    return np.clip((np.asarray(pchembl, dtype=float) - 5.0) / 4.0, 0.0, 1.0)


def compute_components(c: pd.DataFrame) -> pd.DataFrame:
    """Add c_<component> columns (NaN = missing) to an aggregated candidate table."""
    c = c.copy()
    max_assoc = c["association_score"].max(skipna=True)
    c["c_target_association"] = c["association_score"] / max_assoc if max_assoc and max_assoc > 0 else np.nan
    c["c_potency"] = potency_component(c["median_pchembl"])
    c.loc[c["median_pchembl"].isna(), "c_potency"] = np.nan

    replication = np.clip(c["n_documents"].fillna(0) / 5.0, 0, 1)
    consistency = np.where(c["n_measurements"].fillna(0) >= 2,
                           np.clip(1 - c["sd_pchembl"].fillna(0) / 1.5, 0, 1), 0.5)
    corroborated = c.get("bindingdb_corroborated", pd.Series(False, index=c.index)).fillna(False).astype(float)
    c["c_evidence_quality"] = 0.5 * replication + 0.3 * consistency + 0.2 * corroborated

    phase = pd.to_numeric(c.get("max_phase"), errors="coerce")
    c["c_clinical_maturity"] = np.clip(phase.fillna(0), 0, 4) / 4.0

    qed = pd.to_numeric(c.get("qed"), errors="coerce")
    pains = pd.to_numeric(c.get("pains_alerts"), errors="coerce").fillna(0)
    c["c_drug_likeness"] = qed * np.where(pains > 0, 0.5, 1.0)
    return c


def score(c: pd.DataFrame, weights: dict[str, float] | None = None, n_draws: int = 300,
          seed: int = 7) -> pd.DataFrame:
    """Rank candidates. Expects columns produced by ``compute_components``."""
    w = normalise_weights(weights)
    if c.empty:
        return c.assign(score=pd.Series(dtype=float), rank=pd.Series(dtype=int))
    c = c.copy()
    comp = np.column_stack([c[f"c_{k}"].to_numpy(dtype=float) for k in COMPONENTS])
    missing = np.isnan(comp)
    wv = np.array([w[k] for k in COMPONENTS])
    point = np.nan_to_num(comp, nan=0.0) @ wv
    c["score"] = np.round(point, 4)
    c["data_completeness"] = 1 - missing[:, wv > 0].mean(axis=1) if (wv > 0).any() else 1.0

    # ---------------- Monte-Carlo uncertainty ----------------
    rng = np.random.default_rng(seed)
    n = len(c)
    med = c["median_pchembl"].to_numpy(dtype=float)
    nmeas = c["n_measurements"].fillna(1).to_numpy(dtype=float)
    sd = c["sd_pchembl"].fillna(0).to_numpy(dtype=float)
    se = np.where(nmeas >= 2, np.maximum(sd, 0.1) / np.sqrt(np.maximum(nmeas, 1)), SINGLE_MEASUREMENT_SD)
    pot_idx = COMPONENTS.index("potency")
    alpha = 50 * wv + 1e-6
    draws = np.empty((n_draws, n))
    for d in range(n_draws):
        sample = comp.copy()
        sample[:, pot_idx] = np.where(np.isnan(med), np.nan, potency_component(rng.normal(med, se)))
        sample = np.where(np.isnan(sample), rng.uniform(0, 1, sample.shape), sample)
        wd = rng.dirichlet(alpha) if wv.sum() > 0 else wv
        wd = np.where(wv > 0, wd, 0)
        wd = wd / wd.sum()
        draws[d] = sample @ wd
    ranks = (-draws).argsort(axis=1).argsort(axis=1) + 1
    c["score_lo"] = np.round(np.percentile(draws, 5, axis=0), 4)
    c["score_hi"] = np.round(np.percentile(draws, 95, axis=0), 4)
    c["rank_lo"] = np.percentile(ranks, 5, axis=0).astype(int)
    c["rank_hi"] = np.percentile(ranks, 95, axis=0).astype(int)

    c = c.sort_values(["score", "n_documents"], ascending=[False, False]).reset_index(drop=True)
    c["rank"] = np.arange(1, len(c) + 1)
    c["confidence"] = [_confidence(r) for r in c.itertuples()]
    c["explanation"] = [explain(row, w) for _, row in c.iterrows()]
    return c


def _confidence(row) -> str:
    width = row.rank_hi - row.rank_lo
    if row.data_completeness < 0.8 or row.n_documents <= 1:
        return "low"
    if width <= max(5, 0.05 * row.rank_hi) and row.n_documents >= 3:
        return "high"
    return "medium"


def explain(row: pd.Series, weights: dict[str, float]) -> str:
    parts = []
    for k in sorted(COMPONENTS, key=lambda k: -weights[k] * np.nan_to_num(row.get(f"c_{k}", 0.0))):
        v = row.get(f"c_{k}")
        if weights[k] == 0:
            continue
        if v is None or (isinstance(v, float) and np.isnan(v)):
            parts.append(f"{COMPONENT_LABELS[k]}: MISSING (counted as 0)")
        else:
            parts.append(f"{COMPONENT_LABELS[k]}: {v:.2f} x w{weights[k]:.2f} = {v * weights[k]:.3f}")
    return " | ".join(parts)


def contributions(c: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.DataFrame:
    """Long-format weighted contributions (for stacked bar charts)."""
    w = normalise_weights(weights)
    rows = []
    for _, r in c.iterrows():
        for k in COMPONENTS:
            v = r.get(f"c_{k}")
            rows.append({"molecule_chembl_id": r["molecule_chembl_id"], "label": r.get("display_name"),
                         "component": COMPONENT_LABELS[k], "contribution": 0.0 if pd.isna(v) else v * w[k]})
    return pd.DataFrame(rows)
