"""Europe PMC REST client (https://europepmc.org/RestfulWebService).

Used for (a) supporting citations for target-disease links and (b) a
literature *novelty check*: how often a compound is co-mentioned with the
condition.

Searches are restricted to titles and abstracts (TITLE_ABS).

Limitations: keyword co-occurrence is a coarse proxy. Zero hits does NOT prove
novelty (synonyms, code names, patents, non-indexed or non-English literature
may be missed) and many hits does not prove efficacy.
"""
from __future__ import annotations

import re

from ..http import HttpClient, SourceUnavailable

URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
SOURCE = "Europe PMC"


def _quote(term: str) -> str:
    term = re.sub(r'["()]', " ", term).strip()
    return f'"{term}"'


def build_query(entity_terms: list[str], condition_terms: list[str]) -> str:
    """Title/abstract co-mention query (full-text matching produced many irrelevant hits)."""
    ents = " OR ".join(_quote(t) for t in entity_terms if t)
    conds = " OR ".join(_quote(t) for t in condition_terms if t)
    return f"TITLE_ABS:({ents}) AND TITLE_ABS:({conds})"


class EuropePMCClient:
    def __init__(self, http: HttpClient):
        self.http = http

    def search(self, query: str, page_size: int = 5) -> dict:
        """Return {'query', 'hit_count', 'papers': [...]} or hit_count=None if unavailable."""
        try:
            data = self.http.request_json(
                SOURCE, URL,
                params={"query": query, "format": "json", "pageSize": page_size, "resultType": "lite",
                        "sort": "CITED desc"},
                retries=1,
            )
        except SourceUnavailable:
            return {"query": query, "hit_count": None, "papers": [], "error": "Europe PMC unavailable"}
        papers = []
        for r in ((data or {}).get("resultList") or {}).get("result", []):
            papers.append({
                "title": r.get("title"),
                "authors": r.get("authorString"),
                "journal": r.get("journalTitle"),
                "year": r.get("pubYear"),
                "pmid": r.get("pmid"),
                "doi": r.get("doi"),
                "cited_by": r.get("citedByCount"),
                "url": paper_url(r),
            })
        return {"query": query, "hit_count": int((data or {}).get("hitCount", 0)), "papers": papers}


def paper_url(rec: dict) -> str:
    if rec.get("pmid"):
        return f"https://europepmc.org/article/MED/{rec['pmid']}"
    if rec.get("doi"):
        return f"https://doi.org/{rec['doi']}"
    return f"https://europepmc.org/article/{rec.get('source', 'MED')}/{rec.get('id', '')}"
