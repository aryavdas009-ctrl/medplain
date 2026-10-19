"""Literature evidence & novelty assessment (Europe PMC).

Novelty categories are deliberately conservative:
* "no co-mention found"  - 0 hits. A *candidate* novel hypothesis; NOT proof of
                            novelty (check synonyms, patents, conference abstracts).
* "sparse"               - 1-5 hits: some prior work; read them before claiming novelty.
* "established"          - >5 hits: the compound-condition link is already studied.
"""
from __future__ import annotations

from .sources.europepmc import EuropePMCClient, build_query


# Extra search terms for conditions relevant to post-surgical fibrosis / regeneration.
CONDITION_SYNONYMS = {
    "fibrosis": ["fibrotic", "postoperative adhesion", "postsurgical fibrosis", "scar formation"],
    "keloid": ["hypertrophic scar"],
    "idiopathic pulmonary fibrosis": ["pulmonary fibrosis"],
}


def condition_terms(disease_name: str, extra: list[str] | None = None) -> list[str]:
    terms = [disease_name, *CONDITION_SYNONYMS.get(disease_name.lower(), []), *(extra or [])]
    seen: set[str] = set()
    return [t for t in terms if t and not (t.lower() in seen or seen.add(t.lower()))]


def novelty_label(hits: int | None) -> str:
    if hits is None:
        return "unknown (literature service unavailable)"
    if hits == 0:
        return "no co-mention found"
    if hits <= 5:
        return "sparse"
    return "established"


def compound_condition_literature(epmc: EuropePMCClient, names: list[str], cond_terms: list[str],
                                  page_size: int = 5) -> dict:
    names = [n for n in names if n and len(n) >= 3]
    if not names:
        return {"query": "", "hit_count": None, "papers": [], "novelty": "unknown (no searchable name)"}
    res = epmc.search(build_query(names, cond_terms), page_size=page_size)
    res["novelty"] = novelty_label(res.get("hit_count"))
    return res


def target_condition_literature(epmc: EuropePMCClient, symbol: str, target_name: str,
                                cond_terms: list[str], page_size: int = 3) -> dict:
    return epmc.search(build_query([symbol, target_name], cond_terms), page_size=page_size)
