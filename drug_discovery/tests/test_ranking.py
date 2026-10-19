import numpy as np
import pandas as pd
import pytest

from discovery.ranking import COMPONENTS, compute_components, normalise_weights, potency_component, score


def test_weights_normalised_and_validated():
    w = normalise_weights({"potency": 2, "target_association": 2})
    assert sum(w.values()) == pytest.approx(1)
    assert w["drug_likeness"] == 0
    with pytest.raises(ValueError):
        normalise_weights({k: 0 for k in COMPONENTS})


def test_potency_mapping():
    assert potency_component([4, 5, 7, 9, 11]).tolist() == [0, 0, 0.5, 1, 1]


def test_components_bounded_and_missing_kept_as_nan(candidates):
    c = compute_components(candidates)
    for k in COMPONENTS:
        v = c[f"c_{k}"].dropna()
        assert ((v >= 0) & (v <= 1)).all()
    assert np.isnan(c.loc[3, "c_potency"])  # no measurement -> missing, not imputed


def test_scores_sorted_intervals_contain_point(candidates):
    r = score(compute_components(candidates))
    assert r["score"].is_monotonic_decreasing
    assert (r["score_lo"] <= r["score"] + 1e-9).all() and (r["score"] <= r["score_hi"] + 1e-9).all()
    assert (r["rank_lo"] <= r["rank_hi"]).all()
    assert set(r["confidence"]) <= {"high", "medium", "low"}
    pirf = r[r["molecule_chembl_id"] == "CHEMBL1256391"].iloc[0]
    assert "MISSING" in pirf["explanation"]
    assert pirf["data_completeness"] < 1


def test_missing_data_widens_interval(candidates):
    r = score(compute_components(candidates)).set_index("molecule_chembl_id")
    width = r["score_hi"] - r["score_lo"]
    assert width["CHEMBL1256391"] > width["CHEMBL25"]


def test_potency_only_weights_rank_by_potency(candidates):
    r = score(compute_components(candidates), {"potency": 1})
    measured = r.dropna(subset=["median_pchembl"])
    assert measured["median_pchembl"].is_monotonic_decreasing


def test_deterministic(candidates):
    c = compute_components(candidates)
    pd.testing.assert_frame_equal(score(c), score(c))


def test_empty():
    assert score(pd.DataFrame(columns=["c_" + k for k in COMPONENTS])).empty
