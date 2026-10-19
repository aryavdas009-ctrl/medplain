"""PubChem PUG-REST client (https://pubchem.ncbi.nlm.nih.gov/docs/pug-rest).

Used for cross-referencing compounds (CID, synonyms) by InChIKey.
Limitation: PubChem asks for <= 5 requests/second; we look up only the
top-ranked candidates.
"""
from __future__ import annotations

from ..http import HttpClient, SourceUnavailable

BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
SOURCE = "PubChem"


class PubChemClient:
    def __init__(self, http: HttpClient):
        self.http = http

    def cid_for_inchikey(self, inchikey: str) -> int | None:
        if not inchikey:
            return None
        try:
            data = self.http.request_json(SOURCE, f"{BASE}/compound/inchikey/{inchikey}/cids/JSON", retries=1)
        except SourceUnavailable:
            return None
        cids = ((data or {}).get("IdentifierList") or {}).get("CID") or []
        return int(cids[0]) if cids else None

    def synonyms(self, cid: int, limit: int = 8) -> list[str]:
        try:
            data = self.http.request_json(SOURCE, f"{BASE}/compound/cid/{cid}/synonyms/JSON", retries=1)
        except SourceUnavailable:
            return []
        info = ((data or {}).get("InformationList") or {}).get("Information") or [{}]
        return (info[0].get("Synonym") or [])[:limit]


def compound_url(cid: int) -> str:
    return f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}"
