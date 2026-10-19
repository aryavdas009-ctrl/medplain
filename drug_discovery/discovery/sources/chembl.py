"""ChEMBL REST client (https://www.ebi.ac.uk/chembl/api/data).

All activity values returned here are *experimentally measured* values curated
by ChEMBL from the literature/deposited datasets.

Limitations:
* pChEMBL values are only computed for comparable dose-response endpoints
  (IC50, EC50, Ki, Kd, ... in molar units). Single-point % inhibition data are
  excluded by our filters.
* Values from different assays/labs are not strictly comparable.
* ``data_validity_comment`` flags (e.g. "Outside typical range") are kept and
  surfaced; flagged rows are excluded from potency summaries.
* The API is paginated and can be slow; we cap activities per target.
"""
from __future__ import annotations

import logging

import pandas as pd

from ..http import HttpClient

log = logging.getLogger("discovery.chembl")
BASE = "https://www.ebi.ac.uk/chembl/api/data"
SOURCE = "ChEMBL"

ACTIVITY_FIELDS = [
    "activity_id", "molecule_chembl_id", "molecule_pref_name", "canonical_smiles", "standard_type",
    "standard_relation", "standard_value", "standard_units", "pchembl_value", "assay_chembl_id",
    "assay_type", "assay_description", "document_chembl_id", "document_year", "data_validity_comment",
    "potential_duplicate", "target_chembl_id", "target_organism",
]


class ChEMBLClient:
    def __init__(self, http: HttpClient):
        self.http = http

    def targets_for_uniprot(self, accession: str) -> list[dict]:
        data = self.http.request_json(
            SOURCE, f"{BASE}/target.json",
            params={"target_components__accession": accession, "target_type": "SINGLE PROTEIN",
                    "only": "target_chembl_id,pref_name,organism,target_type", "limit": 20},
        )
        targets = (data or {}).get("targets", [])
        return [t for t in targets if t.get("organism") == "Homo sapiens"]

    def activities(self, target_chembl_id: str, max_records: int = 1500, page_size: int = 1000,
                   molecule_ids: list[str] | None = None) -> pd.DataFrame:
        """Dose-response activities with a pChEMBL value for one target.

        Without ``molecule_ids`` the most potent ``max_records`` records are
        returned (ordered by pChEMBL); pass ``molecule_ids`` to fetch the
        complete measurement set for specific molecules.
        """
        if molecule_ids:
            frames = [self._activities(target_chembl_id, 10_000, page_size, ",".join(molecule_ids[i:i + 40]))
                      for i in range(0, len(molecule_ids), 40)]
            return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=ACTIVITY_FIELDS)
        return self._activities(target_chembl_id, max_records, page_size, None)

    def _activities(self, target_chembl_id: str, max_records: int, page_size: int,
                    molecule_filter: str | None) -> pd.DataFrame:
        rows: list[dict] = []
        offset = 0
        while offset < max_records:
            params = {
                "target_chembl_id": target_chembl_id,
                "pchembl_value__isnull": "false",
                "only": ",".join(ACTIVITY_FIELDS),
                "limit": min(page_size, max_records - offset),
                "offset": offset,
                "order_by": "-pchembl_value",
            }
            if molecule_filter:
                params["molecule_chembl_id__in"] = molecule_filter
            data = self.http.request_json(SOURCE, f"{BASE}/activity.json", params=params)
            batch = (data or {}).get("activities", [])
            rows.extend(batch)
            if not batch or not (data.get("page_meta") or {}).get("next"):
                break
            offset += len(batch)
        df = pd.DataFrame(rows, columns=ACTIVITY_FIELDS)
        if not df.empty:
            df["pchembl_value"] = pd.to_numeric(df["pchembl_value"], errors="coerce")
            df["standard_value"] = pd.to_numeric(df["standard_value"], errors="coerce")
            df["document_year"] = pd.to_numeric(df["document_year"], errors="coerce")
        log.info("ChEMBL %s: %d activities", target_chembl_id, len(df))
        return df

    def mechanisms(self, target_chembl_id: str) -> pd.DataFrame:
        """Curated drug mechanisms (approved drugs and clinical candidates) for a target."""
        data = self.http.request_json(
            SOURCE, f"{BASE}/mechanism.json",
            params={"target_chembl_id": target_chembl_id, "limit": 200,
                    "only": "molecule_chembl_id,mechanism_of_action,action_type,max_phase"},
        )
        return pd.DataFrame((data or {}).get("mechanisms", []),
                            columns=["molecule_chembl_id", "mechanism_of_action", "action_type", "max_phase"])

    def molecules(self, chembl_ids: list[str]) -> pd.DataFrame:
        """Batch molecule annotations: preferred name, max development phase, type."""
        out: list[dict] = []
        ids = sorted(set(chembl_ids))
        for i in range(0, len(ids), 50):
            chunk = ids[i : i + 50]
            data = self.http.request_json(
                SOURCE, f"{BASE}/molecule.json",
                params={"molecule_chembl_id__in": ",".join(chunk), "limit": 50,
                        "only": "molecule_chembl_id,pref_name,max_phase,molecule_type,first_approval,"
                                "molecule_structures,withdrawn_flag,black_box_warning"},
            )
            for m in (data or {}).get("molecules", []):
                structs = m.get("molecule_structures") or {}
                out.append({
                    "molecule_chembl_id": m["molecule_chembl_id"],
                    "pref_name": m.get("pref_name"),
                    "max_phase": _to_float(m.get("max_phase")),
                    "molecule_type": m.get("molecule_type"),
                    "first_approval": m.get("first_approval"),
                    "withdrawn_flag": bool(m.get("withdrawn_flag")),
                    "black_box_warning": bool(m.get("black_box_warning")),
                    "standard_inchi_key": structs.get("standard_inchi_key"),
                    "smiles": structs.get("canonical_smiles"),
                })
        return pd.DataFrame(out)


def _to_float(v):
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def molecule_url(chembl_id: str) -> str:
    return f"https://www.ebi.ac.uk/chembl/explore/compound/{chembl_id}"


def document_url(doc_id: str) -> str:
    return f"https://www.ebi.ac.uk/chembl/explore/document/{doc_id}"


def assay_url(assay_id: str) -> str:
    return f"https://www.ebi.ac.uk/chembl/explore/assay/{assay_id}"
