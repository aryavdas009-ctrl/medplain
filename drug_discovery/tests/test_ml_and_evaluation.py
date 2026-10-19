import numpy as np
import pandas as pd
import pytest

from conftest import make_activities
from discovery.chemistry import RDKIT_AVAILABLE
from discovery.evaluation import evaluate_rankings, precision_at_k
from discovery.ml import evaluate_and_predict, prepare_dataset
from discovery.ranking import compute_components


def _series_activities(n=60, seed=0):
    """Homologous series: alkyl chains on different ring systems; activity rises with chain length."""
    rng = np.random.default_rng(seed)
    rings = ["c1ccccc1", "c1ccncc1", "C1CCCCC1", "c1ccsc1", "C1CCNCC1", "c1ccoc1"]
    rows, aid = [], 0
    for i in range(n):
        ring, chain = rings[i % len(rings)], i // len(rings) + 1
        smi = "C" * chain + ring
        for rep in range(2):  # replicate measurements of the same molecule
            aid += 1
            rows.append({"activity_id": aid, "molecule_chembl_id": f"CHEMBL{1000 + i}", "canonical_smiles": smi,
                         "pchembl_value": 5 + 0.3 * chain + rng.normal(0, 0.1), "target_symbol": "T1"})
    return make_activities(rows).assign(target_symbol="T1")


@pytest.mark.skipif(not RDKIT_AVAILABLE, reason="RDKit")
def test_dataset_dedupes_molecules_before_split():
    d = prepare_dataset(_series_activities(), "T1")
    assert d["molecule_chembl_id"].is_unique
    assert len(d) == 60
    assert d["scaffold"].nunique() == 6


@pytest.mark.skipif(not RDKIT_AVAILABLE, reason="RDKit")
def test_qsar_reports_baselines_and_marks_predictions():
    acts = _series_activities()
    q = pd.DataFrame({"molecule_chembl_id": ["Q1"], "smiles": ["CCCCc1ccccc1"]})
    out = evaluate_and_predict(acts, "T1", q)
    assert out["ok"]
    assert set(out["table"]["model"]) == {"random_forest", "mean_baseline", "1nn_baseline"}
    assert set(out["table"]["split"]) == {"scaffold split (primary)", "random split (optimistic)"}
    p = out["predictions"].iloc[0]
    assert "PREDICTION" in p["label"] and bool(p["in_domain"])


def test_qsar_refuses_tiny_datasets():
    out = evaluate_and_predict(_series_activities(10), "T1")
    assert not out["ok"] and "need" in out["message"]


def test_precision_at_k():
    assert precision_at_k(np.array([1, 0, 1, 0]), np.array([4, 3, 2, 1]), 2) == 0.5


def test_evaluation_insufficient_positives(candidates):
    ev = evaluate_rankings(compute_components(candidates), pd.DataFrame({"chembl_id": ["CHEMBL25"]}))
    assert "Insufficient" in ev["summary"] and ev["table"].empty


def test_evaluation_runs_and_flags_leaky_method():
    n = 40
    rng = np.random.default_rng(1)
    c = pd.DataFrame({
        "molecule_chembl_id": [f"CHEMBL{i}" for i in range(n)],
        "target_symbol": "T", "association_score": 0.3,
        "median_pchembl": np.r_[np.full(5, 9.0), rng.uniform(5, 7, n - 5)],
        "sd_pchembl": 0.2, "n_measurements": 3, "n_documents": rng.integers(1, 5, n),
        "max_phase": np.r_[np.full(5, 4), np.zeros(n - 5)], "qed": 0.5, "pains_alerts": 0,
        "display_name": [f"c{i}" for i in range(n)],
    })
    clinical = pd.DataFrame({"chembl_id": [f"CHEMBL{i}" for i in range(5)]})
    ev = evaluate_rankings(compute_components(c), clinical)
    t = ev["table"].set_index("method")
    assert t.loc["potency only", "average_precision"] == pytest.approx(1.0)
    assert "[LEAKY]" in " ".join(t.index)
    assert ev["n_pos"] == 5
