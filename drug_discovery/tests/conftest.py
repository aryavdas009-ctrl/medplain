import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Real, well-known structures used as fixtures (aspirin, ibuprofen, caffeine, pirfenidone, nintedanib).
SMILES = {
    "CHEMBL25": "CC(=O)Oc1ccccc1C(=O)O",
    "CHEMBL521": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "CHEMBL113": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "CHEMBL1256391": "Cc1ccc(=O)n(-c2ccccc2)c1",
    "CHEMBL502835": "COC(=O)c1ccc2c(c1)NC(=O)/C2=C(\\Nc1ccc(N(C)C(=O)CN2CCN(C)CC2)cc1)c1ccccc1",
}


def make_activities(rows):
    base = {"activity_id": None, "molecule_chembl_id": None, "molecule_pref_name": None, "canonical_smiles": None,
            "standard_type": "IC50", "standard_relation": "=", "standard_value": 100.0, "standard_units": "nM",
            "pchembl_value": 7.0, "assay_chembl_id": "CHEMBL_A1", "assay_type": "B", "assay_description": "x",
            "document_chembl_id": "CHEMBL_D1", "document_year": 2015, "data_validity_comment": None,
            "potential_duplicate": 0, "target_chembl_id": "CHEMBL_T", "target_organism": "Homo sapiens"}
    return pd.DataFrame([{**base, **r} for r in rows], columns=list(base) + sorted({k for r in rows for k in r} - set(base)))


@pytest.fixture
def activities():
    rows = []
    aid = 1
    for mid, smi in SMILES.items():
        for j, p in enumerate([6.0, 6.4, 6.2]):
            rows.append({"activity_id": aid, "molecule_chembl_id": mid, "canonical_smiles": smi,
                         "pchembl_value": p + (0.5 if mid == "CHEMBL502835" else 0),
                         "document_chembl_id": f"DOC{j}", "assay_chembl_id": f"A{aid}"})
            aid += 1
    return make_activities(rows)


@pytest.fixture
def candidates():
    df = pd.DataFrame({
        "molecule_chembl_id": list(SMILES),
        "smiles": list(SMILES.values()),
        "target_symbol": ["TGFBR1", "TGFBR1", "PDGFRB", "PDGFRB", "PDGFRB"],
        "association_score": [0.4, 0.4, 0.2, 0.2, 0.2],
        "median_pchembl": [8.0, 6.0, 5.5, np.nan, 7.5],
        "max_pchembl": [8.2, 6.0, 5.5, np.nan, 7.9],
        "sd_pchembl": [0.2, np.nan, np.nan, np.nan, 0.3],
        "n_measurements": [5, 1, 1, 0, 4],
        "n_documents": [4, 1, 1, 0, 3],
        "max_phase": [4, 4, np.nan, 3, 4],
        "qed": [0.55, 0.82, 0.54, 0.6, 0.4],
        "pains_alerts": [0, 0, 0, 0, 0],
        "bindingdb_corroborated": [True, False, False, False, False],
        "display_name": ["ASPIRIN", "IBUPROFEN", "CAFFEINE", "PIRFENIDONE", "NINTEDANIB"],
    })
    return df
