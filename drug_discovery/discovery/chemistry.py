"""RDKit-based cheminformatics. Every value here is COMPUTED, not measured.

Methods (all standard, documented RDKit implementations):
* Descriptors: MolWt, Crippen MolLogP (Wildman & Crippen 1999), TPSA (Ertl 2000),
  Lipinski HBD/HBA, rotatable bonds.
* QED drug-likeness (Bickerton et al., Nat Chem 2012) - a heuristic, 0-1.
* PAINS substructure alerts (Baell & Holloway, J Med Chem 2010) - flags assay
  interference risk, not proof of interference.
* Morgan/ECFP4-like fingerprints (radius 2, 2048 bits) + Tanimoto similarity.
* Bemis-Murcko scaffolds - used for leakage-safe train/test splitting.
"""
from __future__ import annotations

import logging
from functools import lru_cache

import numpy as np
import pandas as pd

log = logging.getLogger("discovery.chemistry")

try:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import QED, Crippen, Descriptors, Draw, Lipinski, rdFingerprintGenerator, rdMolDescriptors
    from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    RDKIT_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only without RDKit
    RDKIT_AVAILABLE = False
    log.warning("RDKit not installed: chemistry features disabled")

DESCRIPTOR_COLUMNS = ["mol_weight", "clogp", "tpsa", "hbd", "hba", "rot_bonds", "qed",
                      "lipinski_violations", "pains_alerts", "heavy_atoms"]


@lru_cache(maxsize=1)
def _pains_catalog():
    params = FilterCatalogParams()
    params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
    return FilterCatalog(params)


@lru_cache(maxsize=1)
def _morgan_gen():
    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def mol_from_smiles(smiles: str | None):
    if not RDKIT_AVAILABLE or not smiles or not isinstance(smiles, str):
        return None
    return Chem.MolFromSmiles(smiles)


def is_valid_smiles(smiles: str | None) -> bool:
    if not RDKIT_AVAILABLE:
        return bool(smiles)
    return mol_from_smiles(smiles) is not None


def descriptors(smiles: str) -> dict:
    mol = mol_from_smiles(smiles)
    if mol is None:
        return {c: np.nan for c in DESCRIPTOR_COLUMNS} | {"pains_names": ""}
    mw = Descriptors.MolWt(mol)
    logp = Crippen.MolLogP(mol)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    violations = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)
    pains = [m.GetDescription() for m in _pains_catalog().GetMatches(mol)]
    try:
        qed = QED.qed(mol)
    except Exception:  # QED fails on a few exotic structures
        qed = np.nan
    return {
        "mol_weight": round(mw, 2),
        "clogp": round(logp, 2),
        "tpsa": round(rdMolDescriptors.CalcTPSA(mol), 2),
        "hbd": hbd,
        "hba": hba,
        "rot_bonds": rdMolDescriptors.CalcNumRotatableBonds(mol),
        "qed": round(qed, 3) if qed == qed else np.nan,
        "lipinski_violations": violations,
        "pains_alerts": len(pains),
        "heavy_atoms": mol.GetNumHeavyAtoms(),
        "pains_names": "; ".join(pains),
    }


def add_descriptors(df: pd.DataFrame, smiles_col: str = "smiles") -> pd.DataFrame:
    if df.empty:
        return df.assign(**{c: pd.Series(dtype=float) for c in DESCRIPTOR_COLUMNS}, pains_names="")
    desc = pd.DataFrame([descriptors(s) for s in df[smiles_col]], index=df.index)
    return pd.concat([df.drop(columns=[c for c in desc.columns if c in df.columns]), desc], axis=1)


def inchikey(smiles: str) -> str | None:
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(mol)
    except Exception:
        return None


def murcko_scaffold(smiles: str) -> str:
    mol = mol_from_smiles(smiles)
    if mol is None:
        return ""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        return ""


def fingerprint(smiles: str):
    mol = mol_from_smiles(smiles)
    return _morgan_gen().GetFingerprint(mol) if mol is not None else None


def fingerprint_matrix(smiles_list: list[str]) -> np.ndarray:
    """Dense 0/1 Morgan fingerprint matrix (rows for invalid SMILES are all-zero)."""
    mat = np.zeros((len(smiles_list), 2048), dtype=np.uint8)
    for i, s in enumerate(smiles_list):
        fp = fingerprint(s)
        if fp is not None:
            DataStructs.ConvertToNumpyArray(fp, mat[i])
    return mat


def tanimoto_matrix(smiles_list: list[str]) -> np.ndarray:
    """Pairwise Tanimoto similarity; NaN where a SMILES could not be parsed."""
    fps = [fingerprint(s) for s in smiles_list]
    out = np.full((len(fps), len(fps)), np.nan)
    ok = [i for i, f in enumerate(fps) if f is not None]
    for i in ok:
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], [fps[j] for j in ok])
        out[i, ok] = sims
    return out


def mol_svg(smiles: str, width: int = 320, height: int = 240) -> str | None:
    mol = mol_from_smiles(smiles)
    if mol is None:
        return None
    drawer = Draw.rdMolDraw2D.MolDraw2DSVG(width, height)
    drawer.drawOptions().clearBackground = False
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()
