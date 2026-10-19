"""Exports: CSV/JSON tables and a self-contained Markdown/HTML research report."""
from __future__ import annotations

import html
import json
from datetime import datetime, timezone

import pandas as pd

from .ranking import COMPONENT_LABELS
from .sources.chembl import molecule_url

EXPORT_COLUMNS = [
    "rank", "molecule_chembl_id", "display_name", "target_symbol", "evidence_class", "median_pchembl",
    "max_pchembl", "sd_pchembl", "n_measurements", "n_documents", "n_assays", "activity_types", "assay_types",
    "max_phase", "stage_for_this_condition", "mechanism_of_action", "other_disease_targets", "score", "score_lo",
    "score_hi", "rank_lo", "rank_hi", "confidence", "data_completeness", "literature_novelty", "literature_hits",
    "qed", "mol_weight", "clogp", "tpsa", "pains_alerts", "limitations", "smiles", "documents",
]


def export_table(ranked: pd.DataFrame) -> pd.DataFrame:
    out = ranked[[c for c in EXPORT_COLUMNS if c in ranked.columns]].copy()
    out["chembl_url"] = out["molecule_chembl_id"].map(molecule_url)
    return out


def markdown_report(result, ranked: pd.DataFrame, weights: dict, evaluation: dict | None = None,
                    ai: dict | None = None, top_n: int = 20) -> str:
    d = result.disease
    meta = result.metadata
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    L = [f"# Therapeutic hypothesis report: {d['name']} ({d['id']})", "",
         f"_Generated {now}. Data retrieved {meta.get('finished_at', 'n/a')} (mode: {meta.get('data_mode', 'n/a')})._", "",
         "> **Scope and caveats.** This report prioritises *hypotheses* for experimental testing. Measured "
         "values are in-vitro target activities curated by ChEMBL; scores are transparent heuristics; "
         "nothing here shows that any compound treats fibrosis or improves regeneration.", "",
         "## 1. Condition", d.get("description") or "(no description)", "",
         "## 2. Targets examined", "",
         "| Symbol | Name | Association | Evidence types | Compounds measured | Evidence |",
         "|---|---|---|---|---|---|"]
    for _, t in result.targets.iterrows():
        ev = ", ".join(sorted((t.get("datatype_scores") or {}).keys()))
        n = int(t["n_compounds"]) if pd.notna(t.get("n_compounds")) else 0
        assoc = f"{t['association_score']:.3f}" if pd.notna(t.get("association_score")) else "n/a"
        L.append(f"| {t['symbol']} | {t['name']} | {assoc} | {ev} | {n} | [Open Targets]({t.get('evidence_url', '')}) |")
    L += ["", "## 3. Ranking method", "Weighted sum of components (weights normalised to 1):", ""]
    L += [f"- {COMPONENT_LABELS[k]}: **{v:.2f}**" for k, v in weights.items()]
    L += ["", "Uncertainty: Monte-Carlo resampling of measurement noise and weights; 90% intervals reported.", "",
          f"## 4. Top {min(top_n, len(ranked))} candidates", "",
          "| Rank (90% int.) | Compound | Target | Median pChEMBL (n) | Pubs | Max phase | Score (90% int.) | Confidence | Novelty |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in ranked.head(top_n).iterrows():
        pc = f"{r['median_pchembl']:.2f} ({int(r['n_measurements'])})" if pd.notna(r.get("median_pchembl")) else "none"
        ph = r.get("max_phase")
        L.append(f"| {r['rank']} ({r['rank_lo']}-{r['rank_hi']}) | [{r['display_name']}]({molecule_url(r['molecule_chembl_id'])}) "
                 f"| {r['target_symbol']} | {pc} | {int(r.get('n_documents') or 0)} | {'' if pd.isna(ph) else int(ph)} "
                 f"| {r['score']:.3f} ({r['score_lo']:.2f}-{r['score_hi']:.2f}) | {r['confidence']} "
                 f"| {r.get('literature_novelty', 'not checked')} |")
    L += ["", "### Known limitations per candidate", ""]
    L += [f"- **{r['display_name']}**: {r.get('limitations', '')}" for _, r in ranked.head(top_n).iterrows()]
    if evaluation:
        L += ["", "## 5. Retrospective evaluation against baselines", "", evaluation["summary"], ""]
        if not evaluation["table"].empty:
            L.append(evaluation["table"].to_markdown(index=False) if _has_tabulate() else evaluation["table"].to_string(index=False))
    L += ["", "## 6. Literature (Europe PMC)", ""]
    for sym, res in (result.literature.get("targets") or {}).items():
        L.append(f"**{sym}** + condition: {res.get('hit_count')} hits")
        L += [f"- {p.get('title')} ({p.get('journal')}, {p.get('year')}) [{p.get('pmid') or p.get('doi')}]({p.get('url')})"
              for p in res.get("papers", [])]
    if ai:
        L += ["", f"## 7. AI-assisted synthesis ({ai['engine']})", "",
              "> AI-generated interpretation of the evidence above - not itself evidence.", "", ai["text"]]
        if ai.get("unverified_ids"):
            L += ["", f"**Citation check:** identifiers not found in the evidence packet (possible hallucination): "
                  f"{', '.join(ai['unverified_ids'])}"]
    L += ["", "## 8. Data provenance", "", "```", json.dumps(meta.get("provenance_summary", {}), indent=2), "```",
          f"Validated activity records: {len(result.activities)}; excluded: {len(result.excluded)}.", ""]
    if result.warnings:
        L += ["### Warnings"] + [f"- {w}" for w in result.warnings]
    L += ["", "## 9. Sources", "- Open Targets Platform: https://platform.opentargets.org",
          "- ChEMBL: https://www.ebi.ac.uk/chembl (Zdrazil et al., NAR 2024)",
          "- BindingDB: https://www.bindingdb.org", "- PubChem: https://pubchem.ncbi.nlm.nih.gov",
          "- Europe PMC: https://europepmc.org", "- RDKit: https://www.rdkit.org"]
    return "\n".join(L)


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def html_report(markdown_text: str, title: str) -> str:
    """Minimal standalone HTML wrapper (markdown shown pre-formatted if no converter is installed)."""
    try:
        import markdown as md  # optional

        body = md.markdown(markdown_text, extensions=["tables"])
    except ImportError:
        body = f"<pre style='white-space:pre-wrap'>{html.escape(markdown_text)}</pre>"
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            "<style>body{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;"
            "line-height:1.5}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px 6px;"
            "font-size:13px}</style></head><body>" + body + "</body></html>")
