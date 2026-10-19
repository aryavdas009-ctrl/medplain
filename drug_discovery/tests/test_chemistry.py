import numpy as np
import pytest

from discovery import chemistry as ch

pytestmark = pytest.mark.skipif(not ch.RDKIT_AVAILABLE, reason="RDKit not installed")


def test_aspirin_descriptors_match_reference_values():
    d = ch.descriptors("CC(=O)Oc1ccccc1C(=O)O")
    assert d["mol_weight"] == pytest.approx(180.16, abs=0.01)
    assert d["hbd"] == 1 and d["lipinski_violations"] == 0
    assert d["tpsa"] == pytest.approx(63.6, abs=0.1)
    assert 0 < d["qed"] < 1


def test_invalid_smiles_gives_nan_not_crash():
    d = ch.descriptors("this is not smiles")
    assert np.isnan(d["mol_weight"])
    assert ch.inchikey("xx") is None
    assert ch.mol_svg("xx") is None


def test_pains_alert_detected():
    # catechol-containing rhodanine-like ene: classic PAINS (ene_rhod)
    d = ch.descriptors("O=C1NC(=S)SC1=Cc1ccc(O)c(O)c1")
    assert d["pains_alerts"] >= 1


def test_scaffold_and_similarity():
    assert ch.murcko_scaffold("CC(=O)Oc1ccccc1C(=O)O") == "c1ccccc1"
    sim = ch.tanimoto_matrix(["CCO", "CCO", "bad"])
    assert sim[0, 1] == pytest.approx(1.0)
    assert np.isnan(sim[2, 0])


def test_inchikey_and_svg():
    assert ch.inchikey("CC(=O)Oc1ccccc1C(=O)O") == "BSYNRYMUTXBXSQ-UHFFFAOYSA-N"
    assert ch.mol_svg("CCO").startswith("<?xml")
