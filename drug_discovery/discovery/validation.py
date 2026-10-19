"""Data validation. Invalid or questionable records are never silently dropped:
each exclusion is logged with a reason so it can be shown to the user."""
from __future__ import annotations

import logging
import re

import numpy as np
import pandas as pd

from .chemistry import is_valid_smiles

log = logging.getLogger("discovery.validation")

CHEMBL_ID = re.compile(r"^CHEMBL\d+$")
PCHEMBL_RANGE = (1.0, 14.0)  # 100 mM ... 10 fM: anything outside is physically implausible


class ValidationError(ValueError):
    pass


def require_columns(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValidationError(f"{name}: missing required columns {missing}")


def validate_activities(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (clean activities, exclusion log)."""
    require_columns(df, ["activity_id", "molecule_chembl_id", "canonical_smiles", "pchembl_value",
                         "standard_relation", "data_validity_comment", "potential_duplicate"], "activities")
    if df.empty:
        return df.copy(), pd.DataFrame(columns=["activity_id", "molecule_chembl_id", "reason"])

    reasons = pd.Series("", index=df.index, dtype=object)

    def flag(mask: pd.Series, reason: str) -> None:
        mask = mask.fillna(False) & (reasons == "")
        reasons[mask] = reason

    flag(df["molecule_chembl_id"].isna() | ~df["molecule_chembl_id"].astype(str).str.match(CHEMBL_ID),
         "invalid or missing ChEMBL molecule ID")
    flag(df["pchembl_value"].isna(), "missing pChEMBL value")
    pc = pd.to_numeric(df["pchembl_value"], errors="coerce")
    flag((pc < PCHEMBL_RANGE[0]) | (pc > PCHEMBL_RANGE[1]), "pChEMBL outside plausible range 1-14")
    flag(df["standard_relation"].astype(str) != "=", "censored value (relation is not '=')")
    flag(df["data_validity_comment"].notna(), "flagged by ChEMBL curators (data_validity_comment)")
    flag(pd.to_numeric(df["potential_duplicate"], errors="coerce").fillna(0) == 1,
         "potential duplicate of an earlier publication")
    flag(df["canonical_smiles"].isna(), "missing structure")
    smiles_ok = df["canonical_smiles"].map(lambda s: is_valid_smiles(s) if isinstance(s, str) else False)
    flag(~smiles_ok, "SMILES could not be parsed by RDKit")
    flag(df.duplicated("activity_id", keep="first"), "duplicate activity record")

    bad = reasons != ""
    excluded = df.loc[bad, ["activity_id", "molecule_chembl_id"]].assign(
        reason=reasons[bad],
        detail=df.loc[bad, "data_validity_comment"].fillna("") if "data_validity_comment" in df else "",
    )
    clean = df.loc[~bad].copy()
    clean["pchembl_value"] = pc[~bad]
    if bad.any():
        log.info("Validation excluded %d/%d activity records", int(bad.sum()), len(df))
    return clean, excluded


def validate_candidates(df: pd.DataFrame) -> list[str]:
    """Sanity checks on the final candidate table; returns a list of problems (empty = OK)."""
    problems: list[str] = []
    for col in ["molecule_chembl_id", "target_symbol", "score"]:
        if col not in df.columns:
            problems.append(f"missing column {col}")
    if problems:
        return problems
    if df["molecule_chembl_id"].duplicated().any():
        problems.append("duplicate molecules in candidate table")
    s = df["score"].to_numpy(dtype=float)
    if np.any((s < 0) | (s > 1) | np.isnan(s)):
        problems.append("scores outside [0,1] or NaN")
    for col in [c for c in df.columns if c.startswith("c_")]:
        v = pd.to_numeric(df[col], errors="coerce")
        if ((v < 0) | (v > 1)).any():
            problems.append(f"component {col} outside [0,1]")
    return problems
