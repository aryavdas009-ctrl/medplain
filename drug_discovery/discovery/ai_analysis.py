"""AI-assisted research synthesis.

Design principles
* The language model only sees a structured *evidence packet* built from
  retrieved records (IDs, measured values, links). It is told to cite only IDs
  in the packet; afterwards every ChEMBL ID / PMID it mentions is checked
  against the packet and unknown ones are flagged as possible hallucinations.
* LLM output is labelled as AI-generated interpretation, never as evidence.
* Without an API key (or on any API error) a deterministic, rule-based
  synthesis is produced from the same packet, so the feature always works.
"""
from __future__ import annotations

import json
import logging
import os
import re

import pandas as pd
import requests

from .config import Settings, load_settings

log = logging.getLogger("discovery.ai")

SYSTEM_PROMPT = """You are a careful computational drug-discovery scientist reviewing evidence for
therapeutic hypotheses in fibrosis / tissue regeneration. Rules:
1. Use ONLY the evidence packet supplied. Never invent compounds, measurements, trials or references.
2. Cite evidence by the identifiers in the packet (ChEMBL IDs, PMIDs, target symbols). If a claim is not
   supported by the packet, say it is your general background knowledge and mark it [background].
3. Measured in-vitro potency against a target is NOT evidence of anti-fibrotic efficacy. Rankings,
   docking and ML predictions are hypotheses, not proof.
4. Quantify uncertainty (high/medium/low) for every conclusion and say what data would change it.
Write markdown with sections: ## Evidence summary, ## Competing hypotheses, ## Research gaps,
## Uncertainty, ## Experiments needed to test the top hypotheses."""


def build_evidence_packet(result, ranked: pd.DataFrame, top_n: int = 12) -> dict:
    lit = result.literature or {}
    targets = []
    for _, t in result.targets.iterrows():
        tl = (lit.get("targets") or {}).get(t["symbol"], {})
        targets.append({
            "symbol": t["symbol"], "name": t["name"],
            "association_score": _r(t.get("association_score")),
            "evidence_types": t.get("datatype_scores"),
            "n_compounds_measured": int(t.get("n_compounds") or 0) if pd.notna(t.get("n_compounds")) else 0,
            "selection": t.get("selection"),
            "literature_hits_with_condition": tl.get("hit_count"),
            "top_papers": [{"pmid": p.get("pmid"), "title": p.get("title"), "year": p.get("year")}
                           for p in tl.get("papers", [])[:3]],
        })
    cands = []
    for _, r in ranked.head(top_n).iterrows():
        cl = (lit.get("compounds") or {}).get(r["molecule_chembl_id"], {})
        cands.append({
            "rank": int(r["rank"]), "chembl_id": r["molecule_chembl_id"], "name": r.get("display_name"),
            "primary_target": r.get("target_symbol"), "median_pchembl_measured": _r(r.get("median_pchembl")),
            "n_measurements": int(r.get("n_measurements") or 0), "n_publications": int(r.get("n_documents") or 0),
            "max_phase_any_indication": _r(r.get("max_phase")),
            "stage_for_this_condition": _s(r.get("stage_for_this_condition")),
            "mechanism": _s(r.get("mechanism_of_action")),
            "other_disease_targets": _s(r.get("other_disease_targets")),
            "score": _r(r.get("score")), "score_90pct_interval": [_r(r.get("score_lo")), _r(r.get("score_hi"))],
            "rank_90pct_interval": [int(r.get("rank_lo", 0)), int(r.get("rank_hi", 0))],
            "confidence": r.get("confidence"), "limitations": r.get("limitations"),
            "literature_cooccurrence_with_condition": cl.get("hit_count"),
            "novelty": cl.get("novelty"),
            "papers": [{"pmid": p.get("pmid"), "title": p.get("title"), "year": p.get("year")}
                       for p in cl.get("papers", [])[:3]],
        })
    clinical = result.clinical_candidates
    return {
        "condition": result.disease,
        "targets": targets,
        "top_candidates": cands,
        "clinical_candidates_for_condition": [] if clinical.empty else clinical.head(25)[
            ["chembl_id", "name", "stage_for_disease", "mechanisms", "target_symbols"]].to_dict("records"),
        "pipeline_warnings": result.warnings,
    }


def _s(v):
    """Text field or None (NaN/empty -> None so missing values are never truthy)."""
    return v if isinstance(v, str) and v.strip() else None


def _r(v, nd: int = 3):
    try:
        return None if v is None or pd.isna(v) else round(float(v), nd)
    except (TypeError, ValueError):
        return None


def packet_ids(packet: dict) -> set[str]:
    blob = json.dumps(packet)
    return set(re.findall(r"CHEMBL\d+", blob)) | set(re.findall(r'"pmid": "(\d+)"', blob))


def verify_citations(text: str, packet: dict) -> list[str]:
    """Return identifiers cited in ``text`` that do not occur in the evidence packet."""
    known = packet_ids(packet)
    cited = set(re.findall(r"CHEMBL\d+", text))
    cited |= set(re.findall(r"PMID[:\s]*?(\d{5,9})", text, flags=re.I))
    return sorted(c for c in cited if c not in known)


# --------------------------------------------------------------------------- LLM backends
def _call_anthropic(model: str, packet: dict, question: str) -> str:
    import anthropic

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
    resp = client.messages.create(
        model=model, max_tokens=3000, system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"{question}\n\nEVIDENCE PACKET (JSON):\n{json.dumps(packet, default=str)}"}],
    )
    return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")


def _call_openrouter(model: str, packet: dict, question: str) -> str:
    resp = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
        json={"model": model, "max_tokens": 3000, "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{question}\n\nEVIDENCE PACKET (JSON):\n{json.dumps(packet, default=str)}"}]},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def analyse(result, ranked: pd.DataFrame, question: str | None = None, settings: Settings | None = None,
            use_llm: bool = True) -> dict:
    """Return {'text', 'engine', 'unverified_ids', 'packet'}."""
    settings = settings or load_settings()
    packet = build_evidence_packet(result, ranked)
    question = question or ("Summarise the evidence, compare competing therapeutic hypotheses, identify research "
                            "gaps and propose the experiments needed to test the top candidates.")
    if use_llm and settings.llm_provider and not settings.offline:
        try:
            fn = _call_anthropic if settings.llm_provider == "anthropic" else _call_openrouter
            text = fn(settings.llm_model, packet, question)
            return {"text": text, "engine": f"LLM ({settings.llm_provider}: {settings.llm_model})",
                    "unverified_ids": verify_citations(text, packet), "packet": packet}
        except Exception as exc:  # any API/SDK failure -> deterministic fallback
            log.warning("LLM analysis failed, falling back to rule-based synthesis: %s", exc)
            text = rule_based_analysis(packet)
            return {"text": f"> LLM call failed ({type(exc).__name__}); showing rule-based synthesis.\n\n{text}",
                    "engine": "rule-based (fallback)", "unverified_ids": [], "packet": packet}
    return {"text": rule_based_analysis(packet), "engine": "rule-based (no LLM configured)",
            "unverified_ids": [], "packet": packet}


# --------------------------------------------------------------------- deterministic synthesis
def rule_based_analysis(packet: dict) -> str:
    cond = packet["condition"]["name"]
    cands = packet["top_candidates"]
    targets = packet["targets"]
    clinical = packet["clinical_candidates_for_condition"]
    L: list[str] = ["## Evidence summary"]
    if not cands:
        L.append(f"No compounds with measured activity were retrieved for the examined {cond} targets.")
    else:
        top = cands[0]
        L.append(f"{len(cands)} top-ranked candidates were reviewed for **{cond}**. The highest-ranked is "
                 f"**{top['name']}** ({top['chembl_id']}), primary target {top['primary_target']}, "
                 f"median measured pChEMBL {top['median_pchembl_measured']} from {top['n_measurements']} "
                 f"measurement(s) in {top['n_publications']} publication(s); rank 90% interval "
                 f"{top['rank_90pct_interval'][0]}-{top['rank_90pct_interval'][1]}.")
        approved = [c for c in cands if (c["max_phase_any_indication"] or 0) >= 4]
        if approved:
            L.append(f"{len(approved)} of the top candidates are approved drugs (any indication) - repurposing "
                     f"candidates with existing human safety data{' (first 6 shown)' if len(approved) > 6 else ''}: "
                     + ", ".join(f"{c['name']} ({c['chembl_id']})" for c in approved[:6]) + ".")
        in_cond = [c for c in cands if c.get("stage_for_this_condition")]
        if in_cond:
            L.append("Already in clinical development for this condition (i.e. not novel): "
                     + ", ".join(f"{c['name']} [{c['stage_for_this_condition']}]" for c in in_cond) + ".")
    L.append("All potency values are measured in vitro against the molecular target; none of them demonstrates "
             "anti-fibrotic efficacy in tissue, animals or patients.")

    L.append("\n## Competing hypotheses")
    by_target: dict[str, list] = {}
    for c in cands:
        by_target.setdefault(c["primary_target"], []).append(c)
    tmap = {t["symbol"]: t for t in targets}
    for i, (sym, cs) in enumerate(sorted(by_target.items(), key=lambda kv: kv[1][0]["rank"])[:5], 1):
        t = tmap.get(sym, {})
        ev = t.get("evidence_types") or {}
        genetic = "yes" if "genetic_association" in ev else "no"
        clin_hits = [x for x in clinical if sym in (x.get("target_symbols") or [])]
        best = max((c["median_pchembl_measured"] or 0) for c in cs)
        L.append(f"- **H{i}: modulating {sym}** ({t.get('name', '')}). For: association {t.get('association_score')}, "
                 f"human genetic evidence: {genetic}; {len(cs)} top candidate(s), best median pChEMBL {best:.2f}; "
                 f"{t.get('literature_hits_with_condition', 'unknown')} papers co-mention target and condition. "
                 f"Against/unknown: " + ("evidence is text-mining only; " if set(ev) <= {"literature"} and ev else "")
                 + ("no clinical candidate for this condition acts on it; " if not clin_hits else
                    f"clinical precedent exists ({', '.join(x['name'] for x in clin_hits[:3])}); ")
                 + "direction of effect (inhibit vs activate) must be confirmed experimentally.")

    L.append("\n## Research gaps")
    no_cmpd = [t["symbol"] for t in targets if not t["n_compounds_measured"]]
    if no_cmpd:
        L.append(f"- Associated targets with no measured small-molecule activity in ChEMBL: {', '.join(no_cmpd)} "
                 "(possible tool-compound gap, or not small-molecule tractable).")
    lit_only = [t["symbol"] for t in targets if t["evidence_types"] and set(t["evidence_types"]) <= {"literature"}]
    if lit_only:
        L.append(f"- Targets supported only by text-mining: {', '.join(lit_only)} - need mechanistic validation.")
    single = [c["name"] for c in cands if c["n_measurements"] <= 1]
    if single:
        L.append(f"- Candidates resting on a single measurement: {', '.join(single[:8])}.")
    novel = [c["name"] for c in cands if c.get("novelty") == "no co-mention found"]
    if novel:
        L.append(f"- No literature co-mention with the condition (potentially novel hypotheses; verify with "
                 f"synonym/patent searches): {', '.join(novel[:8])}.")
    L.append("- Ontology gap: no dedicated EFO/MONDO concept for post-surgical fibrosis or adhesions; associations "
             "are inherited from broader fibrosis terms and may not transfer to surgical wound biology.")

    L.append("\n## Uncertainty")
    conf = pd.Series([c["confidence"] for c in cands]).value_counts().to_dict() if cands else {}
    L.append(f"Confidence labels among top candidates: {conf}. Rank intervals combine measurement noise "
             "(assumed 0.6 log units for single measurements) and +/-weight perturbations; missing data widen them. "
             "Uncertainty is LOW only where several independent publications agree.")
    for w in packet.get("pipeline_warnings", [])[:5]:
        L.append(f"- Pipeline warning: {w}")

    L.append("\n## Experiments needed to test the top hypotheses")
    L.append("1. Confirm target engagement and potency in an orthogonal assay (e.g. biochemical + cellular).\n"
             "2. Primary human fibroblast assay: TGF-beta1-induced myofibroblast differentiation (alpha-SMA, "
             "COL1A1, contraction) with cytotoxicity counter-screen; include pirfenidone/nintedanib as comparators.\n"
             "3. Test whether target knock-down reproduces the compound effect (on-target vs off-target).\n"
             "4. In vivo model matched to the indication (e.g. rodent peritoneal adhesion or rabbit ear "
             "hypertrophic-scar model for surgical scarring; bleomycin lung model for pulmonary fibrosis), "
             "blinded and randomised, with pre-registered endpoints.\n"
             "5. Assess wound-healing safety: anti-fibrotic agents can impair healing and tensile strength.\n"
             "6. Evaluate local delivery/PK at the surgical site and literature/patent novelty before investment.")
    L.append("\n*Rule-based synthesis generated from retrieved data only; no language model was used.*")
    return "\n".join(L)
