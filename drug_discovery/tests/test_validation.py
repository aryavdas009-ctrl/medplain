from conftest import make_activities

from discovery.validation import validate_activities, validate_candidates


def test_flags_each_problem_with_reason():
    df = make_activities([
        {"activity_id": 1, "molecule_chembl_id": "CHEMBL25", "canonical_smiles": "CC(=O)Oc1ccccc1C(=O)O"},
        {"activity_id": 2, "molecule_chembl_id": "CHEMBL25", "canonical_smiles": "CC(=O)Oc1ccccc1C(=O)O",
         "data_validity_comment": "Outside typical range"},
        {"activity_id": 3, "molecule_chembl_id": "CHEMBL25", "canonical_smiles": "CC(=O)Oc1ccccc1C(=O)O",
         "standard_relation": ">"},
        {"activity_id": 4, "molecule_chembl_id": "CHEMBL25", "canonical_smiles": "not_a_smiles(("},
        {"activity_id": 5, "molecule_chembl_id": "BAD", "canonical_smiles": "CCO"},
        {"activity_id": 6, "molecule_chembl_id": "CHEMBL25", "canonical_smiles": "CCO", "pchembl_value": 20},
        {"activity_id": 7, "molecule_chembl_id": "CHEMBL25", "canonical_smiles": "CCO", "potential_duplicate": 1},
        {"activity_id": 1, "molecule_chembl_id": "CHEMBL25", "canonical_smiles": "CC(=O)Oc1ccccc1C(=O)O"},
    ])
    clean, excl = validate_activities(df)
    assert clean["activity_id"].tolist() == [1]
    reasons = dict(zip(excl["activity_id"].astype(str) + "_" + excl.index.astype(str), excl["reason"]))
    joined = " | ".join(reasons.values())
    for frag in ["curators", "censored", "SMILES", "ChEMBL molecule ID", "plausible range", "duplicate of an earlier",
                 "duplicate activity"]:
        assert frag in joined
    assert len(excl) == 7  # nothing silently dropped


def test_empty_input():
    clean, excl = validate_activities(make_activities([]).iloc[0:0])
    assert clean.empty and excl.empty


def test_candidate_checks(candidates):
    ok = candidates.assign(score=0.5)
    assert validate_candidates(ok) == []
    bad = candidates.assign(score=1.5)
    assert any("outside" in p for p in validate_candidates(bad))


def test_literature_query_and_novelty_labels():
    from discovery.literature import condition_terms, novelty_label
    from discovery.sources.europepmc import build_query

    q = build_query(['ASPIRIN "x"', "CHEMBL25"], ["fibrosis"])
    assert q == 'TITLE_ABS:("ASPIRIN  x" OR "CHEMBL25") AND TITLE_ABS:("fibrosis")'
    assert condition_terms("Fibrosis")[0] == "Fibrosis" and "postoperative adhesion" in condition_terms("fibrosis")
    assert [novelty_label(h) for h in (None, 0, 3, 50)] == [
        "unknown (literature service unavailable)", "no co-mention found", "sparse", "established"]
