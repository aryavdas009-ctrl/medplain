"""BindingDB REST client (https://www.bindingdb.org/rwd/bind/BindingDBRESTfulAPI.jsp).

Provides an *independent* source of measured affinities by UniProt accession,
used to corroborate ChEMBL measurements (many BindingDB records also flow into
ChEMBL, so agreement is not fully independent evidence).

Limitations: the service is intermittently slow/unavailable and its JSON shape
has changed over time. Failures are non-fatal: the pipeline records the outage
and continues with ChEMBL data only.
"""
from __future__ import annotations

import logging

import pandas as pd

from ..http import HttpClient, SourceUnavailable

log = logging.getLogger("discovery.bindingdb")
URL = "https://www.bindingdb.org/rest/getLigandsByUniprots"
SOURCE = "BindingDB"


class BindingDBClient:
    def __init__(self, http: HttpClient):
        self.http = http

    def ligands(self, uniprot: str, cutoff_nm: int = 10000) -> pd.DataFrame:
        try:
            data = self.http.request_json(
                SOURCE, URL, params={"uniprot": uniprot, "cutoff": cutoff_nm, "response": "application/json"},
                timeout=30, retries=1,
            )
        except SourceUnavailable as exc:
            log.warning("BindingDB unavailable for %s: %s", uniprot, exc)
            return pd.DataFrame()
        return parse_bindingdb(data)


def parse_bindingdb(data) -> pd.DataFrame:
    if not data:
        return pd.DataFrame()
    # Response key names vary in case between API versions.
    root = data.get("getLindsByUniprotsResponse") or data.get("getLigandsByUniprotsResponse") or data
    hits = root.get("affinities") if isinstance(root, dict) else None
    if not hits:
        return pd.DataFrame()
    if isinstance(hits, dict):
        hits = [hits]
    rows = []
    for h in hits:
        rows.append({
            "monomerid": h.get("monomerid"),
            "smiles": h.get("smile") or h.get("smiles"),
            "affinity_type": h.get("affinity_type"),
            "affinity": h.get("affinity"),
            "pmid": h.get("pmid"),
            "doi": h.get("doi"),
        })
    return pd.DataFrame(rows)
