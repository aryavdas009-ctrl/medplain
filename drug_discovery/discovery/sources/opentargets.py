"""Open Targets Platform GraphQL client (https://platform.opentargets.org).

Limitations (documented for users):
* Association scores are *relative* evidence-integration scores (0-1), not
  probabilities of causality or of druggability.
* Literature-mining evidence can reflect co-mention rather than mechanism.
* Ontologies lack a dedicated "post-surgical fibrosis" concept; broader parent
  terms (e.g. EFO_0006890 "fibrosis") are used as proxies.
* The schema evolves between releases; queries here were validated against the
  live API in Oct 2026.
"""
from __future__ import annotations

import logging

from ..http import HttpClient

log = logging.getLogger("discovery.opentargets")
URL = "https://api.platform.opentargets.org/api/v4/graphql"
SOURCE = "Open Targets"

DATATYPE_LABELS = {
    "genetic_association": "Human genetic association",
    "somatic_mutation": "Somatic mutation",
    "known_drug": "Known drug / clinical candidate",
    "clinical": "Clinical precedence",
    "affected_pathway": "Affected pathway",
    "rna_expression": "RNA expression",
    "literature": "Text-mined literature",
    "animal_model": "Animal model",
}

_SEARCH_Q = """query($q:String!,$e:[String!]!){search(queryString:$q, entityNames:$e, page:{index:0,size:10}){
  hits{id name entity description}}}"""

_DISEASE_Q = """query($id:String!,$size:Int!){disease(efoId:$id){id name description synonyms{terms relation}
 associatedTargets(page:{index:0,size:$size}){count rows{score datatypeScores{id score}
  target{id approvedSymbol approvedName biotype functionDescriptions
   proteinIds{id source}
   tractability{label modality value}
   pathways{pathway pathwayId topLevelTerm}}}}}}"""

_TARGET_Q = """query($id:String!){target(ensemblId:$id){id approvedSymbol approvedName biotype functionDescriptions
   proteinIds{id source} tractability{label modality value} pathways{pathway pathwayId topLevelTerm}}}"""

_DRUGS_Q = """query($id:String!){disease(efoId:$id){drugAndClinicalCandidates{count rows{maxClinicalStage
  drug{id name drugType maximumClinicalStage mechanismsOfAction{rows{mechanismOfAction actionType targets{id approvedSymbol}}}}}}}}"""


class OpenTargetsClient:
    def __init__(self, http: HttpClient):
        self.http = http

    def _gql(self, query: str, variables: dict) -> dict:
        data = self.http.request_json(SOURCE, URL, method="POST", json_body={"query": query, "variables": variables})
        if data is None:
            return {}
        if data.get("errors"):
            raise ValueError(f"Open Targets GraphQL error: {data['errors'][0].get('message')}")
        return data.get("data") or {}

    def search(self, text: str, entity: str = "disease") -> list[dict]:
        data = self._gql(_SEARCH_Q, {"q": text, "e": [entity]})
        return (data.get("search") or {}).get("hits", [])

    def disease_targets(self, disease_id: str, size: int = 50) -> dict:
        """Disease record plus its top associated targets (with scores, pathways, tractability)."""
        data = self._gql(_DISEASE_Q, {"id": disease_id, "size": size})
        disease = data.get("disease")
        if not disease:
            raise ValueError(f"Unknown disease ID in Open Targets: {disease_id}")
        targets = [_flatten_target(r["target"], r["score"], r["datatypeScores"]) for r in disease["associatedTargets"]["rows"]]
        return {
            "id": disease["id"],
            "name": disease["name"],
            "description": disease.get("description") or "",
            "n_associated_targets": disease["associatedTargets"]["count"],
            "targets": targets,
        }

    def target(self, ensembl_id: str) -> dict | None:
        t = self._gql(_TARGET_Q, {"id": ensembl_id}).get("target")
        return _flatten_target(t, None, []) if t else None

    def resolve_symbol(self, symbol: str) -> str | None:
        """Gene symbol -> Ensembl gene ID (exact symbol match only, to avoid silent mis-mapping)."""
        for hit in self.search(symbol, "target"):
            if hit.get("name", "").upper() == symbol.upper() or hit.get("id", "").upper() == symbol.upper():
                return hit["id"]
        # search hits expose the symbol as `name` for targets; fall back to resolving each hit
        for hit in self.search(symbol, "target")[:3]:
            t = self.target(hit["id"])
            if t and t["symbol"].upper() == symbol.upper():
                return t["ensembl_id"]
        return None

    def clinical_candidates(self, disease_id: str) -> list[dict]:
        """Drugs/clinical candidates linked to the disease (indication evidence, any phase)."""
        data = self._gql(_DRUGS_Q, {"id": disease_id})
        rows = ((data.get("disease") or {}).get("drugAndClinicalCandidates") or {}).get("rows", [])
        out = []
        for r in rows:
            d = r.get("drug") or {}
            moa_rows = (d.get("mechanismsOfAction") or {}).get("rows") or []
            out.append({
                "chembl_id": d.get("id"),
                "name": d.get("name"),
                "drug_type": d.get("drugType"),
                "stage_for_disease": r.get("maxClinicalStage"),
                "max_stage_any": d.get("maximumClinicalStage"),
                "mechanisms": "; ".join(m.get("mechanismOfAction") or "" for m in moa_rows),
                "target_symbols": sorted({t["approvedSymbol"] for m in moa_rows for t in (m.get("targets") or [])}),
            })
        return out


def _flatten_target(t: dict, score: float | None, datatype_scores: list[dict]) -> dict:
    uniprot = [p["id"] for p in (t.get("proteinIds") or []) if p.get("source") == "uniprot_swissprot"]
    tract = t.get("tractability") or []
    sm_tract = sorted({x["label"] for x in tract if x.get("modality") == "SM" and x.get("value")})
    ab_tract = sorted({x["label"] for x in tract if x.get("modality") == "AB" and x.get("value")})
    return {
        "ensembl_id": t["id"],
        "symbol": t["approvedSymbol"],
        "name": t.get("approvedName") or "",
        "biotype": t.get("biotype") or "",
        "uniprot_id": uniprot[0] if uniprot else None,
        "function": (t.get("functionDescriptions") or [""])[0],
        "association_score": score,
        "datatype_scores": {d["id"]: round(d["score"], 4) for d in datatype_scores},
        "sm_tractability": sm_tract,
        "ab_tractability": ab_tract,
        "pathways": [
            {"name": p["pathway"], "id": p["pathwayId"], "top_level": p.get("topLevelTerm")}
            for p in (t.get("pathways") or [])
        ],
    }


def evidence_url(ensembl_id: str, disease_id: str) -> str:
    return f"https://platform.opentargets.org/evidence/{ensembl_id}/{disease_id}"
