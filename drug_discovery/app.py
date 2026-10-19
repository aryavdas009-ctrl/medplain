"""Streamlit research dashboard.

Launch:  streamlit run app.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from discovery.ai_analysis import analyse
from discovery.chemistry import RDKIT_AVAILABLE, mol_svg, tanimoto_matrix
from discovery.config import load_settings
from discovery.evaluation import evaluate_rankings
from discovery.http import SourceUnavailable
from discovery.literature import condition_terms
from discovery.logging_setup import setup_logging
from discovery.ml import evaluate_and_predict
from discovery.pipeline import DiscoveryPipeline, DiscoveryResult, available_snapshots, snapshot_path
from discovery.ranking import COMPONENT_LABELS, COMPONENTS, DEFAULT_WEIGHTS, contributions, normalise_weights, score
from discovery.report import export_table, html_report, markdown_report
from discovery.sources.chembl import assay_url, document_url, molecule_url
from discovery.sources.opentargets import DATATYPE_LABELS
from discovery.sources.pubchem import compound_url

setup_logging()
SETTINGS = load_settings()
# Categorical palette (fixed order, validated for colour-vision deficiency).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

st.set_page_config(page_title="FibroDiscover", page_icon="🧬", layout="wide")
st.markdown("""<style>
.block-container{padding-top:1.6rem}
.badge{display:inline-block;padding:2px 8px;border-radius:10px;font-size:12px;margin-right:4px;
       border:1px solid rgba(128,128,128,.4)}
.measured{background:rgba(27,175,122,.15)} .predicted{background:rgba(235,104,52,.15)}
.ai{background:rgba(98,80,214,.15)}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ helpers
def _layout(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), legend_title_text="",
                      font=dict(size=12), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(gridcolor="rgba(128,128,128,.15)")
    fig.update_yaxes(gridcolor="rgba(128,128,128,.15)")
    return fig


@st.cache_data(show_spinner=False)
def _search_diseases(text: str) -> list[dict]:
    pipe = DiscoveryPipeline(SETTINGS)
    return pipe.ot.search(text, "disease")


@st.cache_data(show_spinner=False, max_entries=20)
def _rank(cands: pd.DataFrame, weights_items: tuple) -> pd.DataFrame:
    return score(cands, dict(weights_items))


def ranked_candidates(res: DiscoveryResult, weights: dict) -> pd.DataFrame:
    if res.candidates.empty:
        return res.candidates
    return _rank(res.candidates, tuple(sorted(weights.items())))


def badge(text: str, kind: str) -> str:
    return f"<span class='badge {kind}'>{text}</span>"


def txt(v, default: str = "—") -> str:
    """Display helper: never show 'nan'/'None' to the user."""
    return default if v is None or (isinstance(v, float) and np.isnan(v)) or v == "" else str(v)


def load_snapshot(disease_id: str) -> DiscoveryResult:
    snap = DiscoveryResult.load(snapshot_path(disease_id))
    snap.metadata["data_mode"] = f"bundled snapshot (retrieved {snap.metadata.get('finished_at', '?')})"
    return snap


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🧬 FibroDiscover")
st.sidebar.caption("Evidence-first prioritisation of therapeutic hypotheses for fibrosis & tissue regeneration")

presets = {f"{c['name']} ({c['id']})": c for c in SETTINGS.conditions}
choice = st.sidebar.selectbox("Condition", list(presets) + ["Search Open Targets…"])
if choice == "Search Open Targets…":
    q = st.sidebar.text_input("Search disease/phenotype", "hypertrophic scar")
    hits = []
    if q:
        try:
            hits = _search_diseases(q)
        except (SourceUnavailable, ValueError) as exc:
            st.sidebar.error(f"Search unavailable: {exc}")
    opts = {f"{h['name']} ({h['id']})": {"id": h["id"], "name": h["name"], "note": ""} for h in hits}
    condition = opts[st.sidebar.selectbox("Matches", list(opts))] if opts else None
else:
    condition = presets[choice]
if condition and condition.get("note"):
    st.sidebar.info(condition["note"])

with st.sidebar.expander("Pipeline settings", expanded=False):
    extra = st.text_input("Extra hypothesis targets (gene symbols)", "",
                          help="Comma-separated, e.g. TGFBR1, LOXL2, LPAR1, ITGAV. Labelled 'user hypothesis'.")
    max_targets = st.slider("Top associated targets", 2, 25, min(SETTINGS.max_targets, 8))
    shortlist = st.slider("Compounds kept per target", 10, 150, 50, step=10)
    use_bdb = st.checkbox("Corroborate with BindingDB", True)
    lit_k = st.slider("Literature novelty checks (top-k)", 0, 50, 20)

snaps = available_snapshots()
c1, c2 = st.sidebar.columns(2)
run_live = c1.button("▶ Run live", type="primary", use_container_width=True, disabled=condition is None)
load_snap = c2.button("📦 Snapshot", use_container_width=True,
                      disabled=not (condition and condition["id"] in snaps),
                      help="Load the bundled offline snapshot (real data retrieved earlier)")

if run_live and condition:
    bar = st.progress(0.0, text="Starting…")
    try:
        pipe = DiscoveryPipeline(SETTINGS)
        res = pipe.run(condition["id"], [s for s in extra.split(",") if s.strip()], max_targets, shortlist,
                       use_bindingdb=use_bdb, literature_top_k=lit_k,
                       progress=lambda f, m: bar.progress(min(f, 1.0), text=m))
        st.session_state["result"] = res
        st.session_state.pop("ai", None)
    except (SourceUnavailable, ValueError) as exc:
        bar.empty()
        if condition["id"] in snaps:
            st.warning(f"Live retrieval failed ({exc}). Falling back to the bundled snapshot.")
            st.session_state["result"] = load_snapshot(condition["id"])
        else:
            st.error(f"Live retrieval failed and no snapshot exists for {condition['id']}: {exc}")
    bar.empty()
if load_snap and condition:
    st.session_state["result"] = load_snapshot(condition["id"])
    st.session_state.pop("ai", None)

st.sidebar.markdown("---")
st.sidebar.subheader("Ranking weights")
weights = {k: st.sidebar.slider(COMPONENT_LABELS[k], 0.0, 1.0, float(SETTINGS.weights.get(k, DEFAULT_WEIGHTS[k])),
                                0.05, key=f"w_{k}") for k in COMPONENTS}
try:
    weights = normalise_weights(weights)
except ValueError:
    st.sidebar.error("Set at least one weight above 0.")
    weights = normalise_weights(DEFAULT_WEIGHTS)
st.sidebar.caption("Set *clinical maturity* to 0 to look for novel chemical matter instead of repurposing.")

# ------------------------------------------------------------------ landing
res: DiscoveryResult | None = st.session_state.get("result")
if res is None:
    st.title("FibroDiscover")
    st.markdown(
        "Prioritise **testable therapeutic hypotheses** for post-surgical fibrosis and tissue regeneration "
        "from public evidence.\n\n"
        "1. Pick a condition in the sidebar.\n"
        "2. Press **Run live** (queries Open Targets, ChEMBL, BindingDB, PubChem, Europe PMC; 1–4 min first time, "
        "cached afterwards) or **Snapshot** to load bundled real data offline.\n"
        "3. Explore targets, ranked candidates, evidence, AI synthesis and validation, then export a report.")
    st.markdown(badge("Measured", "measured") + " experimental data from databases &nbsp; "
                + badge("Predicted", "predicted") + " computational output &nbsp; "
                + badge("AI", "ai") + " language-model interpretation", unsafe_allow_html=True)
    st.info("Scientific standard: rankings are hypotheses for experimental testing. In-vitro potency, docking "
            "or ML predictions are **not** evidence that a compound treats fibrosis.")
    st.stop()

ranked = ranked_candidates(res, weights)
d = res.disease
st.title(f"{d['name'].capitalize()}  ·  {d['id']}")
mode = res.metadata.get("data_mode", "unknown")
st.caption(f"Data retrieved {res.metadata.get('finished_at', 'n/a')} · mode: **{mode}** · "
           f"software v{res.metadata.get('software_version')}")
for w in res.warnings:
    st.warning(w)

tabs = st.tabs(["Overview", "Targets", "Candidates", "Evidence detail", "Compare", "AI analysis",
                "Validation", "Export"])

# ================================================================== Overview
with tabs[0]:
    k = st.columns(5)
    k[0].metric("Targets examined", len(res.targets))
    k[1].metric("Candidate compounds", len(ranked))
    k[2].metric("Validated measurements", len(res.activities))
    k[3].metric("Records excluded", len(res.excluded), help="See Validation tab for reasons")
    k[4].metric("Clinical candidates (condition)", len(res.clinical_candidates))
    st.markdown(d.get("description") or "")
    if not ranked.empty:
        left, right = st.columns(2)
        top = ranked.head(25).iloc[::-1]
        fig = go.Figure(go.Scatter(
            x=top["score"], y=top["display_name"], mode="markers",
            marker=dict(size=9, color=SERIES[0]),
            error_x=dict(type="data", symmetric=False, array=top["score_hi"] - top["score"],
                         arrayminus=top["score"] - top["score_lo"], color="rgba(42,120,214,.45)", thickness=2),
            customdata=np.stack([top["target_symbol"], top["score_lo"], top["score_hi"], top["confidence"]], -1),
            hovertemplate="%{y}<br>target %{customdata[0]}<br>score %{x:.3f} (90%: %{customdata[1]:.2f}–"
                          "%{customdata[2]:.2f})<br>confidence %{customdata[3]}<extra></extra>"))
        left.plotly_chart(_layout(fig.update_layout(title="Top 25: score with 90% uncertainty interval"), 620),
                          use_container_width=True)
        cnt = ranked.groupby("target_symbol").agg(compounds=("molecule_chembl_id", "size"),
                                                  best=("median_pchembl", "max")).reset_index()
        fig2 = px.bar(cnt.sort_values("compounds"), x="compounds", y="target_symbol", orientation="h",
                      hover_data={"best": ":.2f"}, color_discrete_sequence=[SERIES[0]],
                      labels={"target_symbol": "", "compounds": "Candidate compounds (primary target)"})
        right.plotly_chart(_layout(fig2.update_layout(title="Candidates per target"), 300), use_container_width=True)
        ev = ranked["evidence_class"].value_counts().reset_index()
        fig3 = px.bar(ev, x="count", y="evidence_class", orientation="h", color_discrete_sequence=[SERIES[2]],
                      labels={"evidence_class": "", "count": "Compounds"})
        right.plotly_chart(_layout(fig3.update_layout(title="Evidence class"), 300), use_container_width=True)
    with st.expander("Data provenance (requests by source and how they were served)"):
        st.json(res.metadata.get("provenance_summary", {}))
        st.json(res.metadata.get("parameters", {}))

# ================================================================== Targets
with tabs[1]:
    t = res.targets.copy()
    if t.empty:
        st.info("No targets.")
    else:
        rows = []
        for _, r in t.iterrows():
            for dt, v in (r.get("datatype_scores") or {}).items():
                rows.append({"target": r["symbol"], "evidence": DATATYPE_LABELS.get(dt, dt), "score": v})
        if rows:
            dts = pd.DataFrame(rows)
            order = t.sort_values("association_score", ascending=False)["symbol"].tolist()
            fig = px.bar(dts, x="target", y="score", color="evidence", barmode="group",
                         category_orders={"target": order}, color_discrete_sequence=SERIES,
                         labels={"score": "Open Targets datatype score", "target": ""})
            st.plotly_chart(_layout(fig.update_layout(title="Why each target is linked to the condition"), 360),
                            use_container_width=True)
        show = t[["symbol", "name", "selection", "association_score", "n_compounds", "n_activities",
                  "uniprot_id", "evidence_url"]].copy()
        st.dataframe(show, use_container_width=True, hide_index=True, column_config={
            "evidence_url": st.column_config.LinkColumn("Evidence", display_text="Open Targets"),
            "association_score": st.column_config.ProgressColumn("Association", min_value=0, max_value=1,
                                                                 format="%.3f")})
        for _, r in t.iterrows():
            with st.expander(f"{r['symbol']} — {r['name']}"):
                st.markdown(f"**Why relevant (data-derived):** {r.get('rationale', '')}")
                if r.get("function"):
                    st.markdown(f"**Function (UniProt via Open Targets):** {r['function'][:900]}")
                pw = r.get("pathways") or []
                if pw:
                    st.markdown("**Reactome pathways:** " + ", ".join(
                        f"[{p['name']}](https://reactome.org/content/detail/{p['id']})" for p in pw[:8]))
                links = [f"[Open Targets evidence]({r['evidence_url']})"]
                if r.get("uniprot_id"):
                    links.append(f"[UniProt {r['uniprot_id']}](https://www.uniprot.org/uniprotkb/{r['uniprot_id']})")
                st.markdown(" · ".join(links))
                lit = (res.literature.get("targets") or {}).get(r["symbol"], {})
                st.markdown(f"**Europe PMC papers co-mentioning target and condition:** {lit.get('hit_count')}")
                for p in lit.get("papers", []):
                    st.markdown(f"- [{p['title']}]({p['url']}) — {p.get('journal')}, {p.get('year')} "
                                f"(cited {p.get('cited_by')})")

# ================================================================== Candidates
with tabs[2]:
    if ranked.empty:
        st.info("No candidates with measured activity were found.")
    else:
        f = st.columns(5)
        tsel = f[0].multiselect("Target", sorted(ranked["target_symbol"].unique()))
        minp = f[1].slider("Min median pChEMBL", 0.0, 11.0, 0.0, 0.5)
        phase = f[2].selectbox("Development phase", ["any", "approved (4)", "clinical (≥1)", "preclinical"])
        conf = f[3].multiselect("Confidence", ["high", "medium", "low"])
        text = f[4].text_input("Search name / ChEMBL ID")
        v = ranked.copy()
        if tsel:
            v = v[v["target_symbol"].isin(tsel)]
        if minp > 0:
            v = v[v["median_pchembl"].fillna(0) >= minp]
        ph = v["max_phase"].fillna(0)
        v = {"any": v, "approved (4)": v[ph >= 4], "clinical (≥1)": v[ph >= 1], "preclinical": v[ph < 1]}[phase]
        if conf:
            v = v[v["confidence"].isin(conf)]
        if text:
            v = v[v["display_name"].str.contains(text, case=False, na=False)
                  | v["molecule_chembl_id"].str.contains(text, case=False, na=False)]
        st.caption(f"{len(v)} of {len(ranked)} candidates. Potency columns are **measured** (ChEMBL); "
                   "score, interval and drug-likeness are **computed**.")
        table = v.assign(chembl_url=v["molecule_chembl_id"].map(molecule_url))
        st.dataframe(table[["rank", "display_name", "target_symbol", "evidence_class", "median_pchembl",
                            "n_measurements", "n_documents", "max_phase", "stage_for_this_condition", "score",
                            "score_lo", "score_hi", "rank_lo", "rank_hi", "confidence", "literature_novelty",
                            "limitations", "chembl_url"]],
                     use_container_width=True, hide_index=True, height=480, column_config={
                         "chembl_url": st.column_config.LinkColumn("Source", display_text="ChEMBL"),
                         "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=1, format="%.3f"),
                         "median_pchembl": st.column_config.NumberColumn("Median pChEMBL", format="%.2f"),
                         "max_phase": st.column_config.NumberColumn("Max phase", format="%d"),
                         "display_name": "Compound", "target_symbol": "Target", "evidence_class": "Evidence",
                         "n_measurements": "Measurements", "n_documents": "Publications",
                         "score_lo": "Score 5%", "score_hi": "Score 95%", "rank_lo": "Rank 5%", "rank_hi": "Rank 95%",
                         "confidence": "Confidence", "literature_novelty": "Literature novelty",
                         "stage_for_this_condition": "Stage (this condition)",
                         "limitations": st.column_config.TextColumn("Known limitations", width="large")})
        contrib = contributions(v.head(15), weights)
        fig = px.bar(contrib, x="contribution", y="label", color="component", orientation="h",
                     color_discrete_sequence=SERIES, category_orders={"label": v.head(15)["display_name"].tolist()},
                     labels={"label": "", "contribution": "Weighted contribution to score"})
        fig.update_traces(marker_line_width=2, marker_line_color="rgba(255,255,255,1)")
        st.plotly_chart(_layout(fig.update_layout(title="What drives each top-15 score", legend=dict(
            orientation="h", y=-0.2)), 520), use_container_width=True)
        if RDKIT_AVAILABLE:
            fig = px.scatter(v, x="qed", y="median_pchembl", color="target_symbol", hover_name="display_name",
                             color_discrete_sequence=SERIES, size_max=10,
                             labels={"qed": "QED drug-likeness (computed)", "median_pchembl": "Median pChEMBL (measured)",
                                     "target_symbol": "Target"})
            fig.update_traces(marker=dict(size=9, line=dict(width=1, color="white")))
            st.plotly_chart(_layout(fig.update_layout(title="Potency vs drug-likeness"), 420),
                            use_container_width=True)

# ================================================================== Evidence detail
with tabs[3]:
    if ranked.empty:
        st.info("No candidates.")
    else:
        labels = {f"#{r['rank']} {r['display_name']} ({r['molecule_chembl_id']})": r["molecule_chembl_id"]
                  for _, r in ranked.head(300).iterrows()}
        mid = labels[st.selectbox("Candidate", list(labels))]
        r = ranked[ranked["molecule_chembl_id"] == mid].iloc[0]
        a, b = st.columns([1, 2])
        with a:
            svg = mol_svg(r.get("smiles")) if isinstance(r.get("smiles"), str) else None
            if svg:
                st.image(svg, use_container_width=True)
            else:
                st.caption("No small-molecule structure available.")
            st.markdown(f"[ChEMBL]({molecule_url(mid)})")
            lit = (res.literature.get("compounds") or {}).get(mid)
            if lit and lit.get("pubchem_cid"):
                st.markdown(f"[PubChem CID {lit['pubchem_cid']}]({compound_url(lit['pubchem_cid'])})")
        with b:
            st.subheader(r["display_name"])
            st.markdown(badge("Measured", "measured") + f" median pChEMBL **{r['median_pchembl']:.2f}** "
                        f"(max {r['max_pchembl']:.2f}, SD {0 if pd.isna(r['sd_pchembl']) else r['sd_pchembl']:.2f}) "
                        f"against **{r['target_symbol']}** from {int(r['n_measurements'])} measurements, "
                        f"{int(r['n_documents'])} publications" if pd.notna(r.get("median_pchembl")) else
                        badge("Curated", "measured") + f" mechanism only: {txt(r.get('mechanism_of_action'))}",
                        unsafe_allow_html=True)
            st.markdown(f"**Rank** {r['rank']} (90% interval {r['rank_lo']}–{r['rank_hi']}) · **score** "
                        f"{r['score']:.3f} ({r['score_lo']:.2f}–{r['score_hi']:.2f}) · **confidence** {r['confidence']}"
                        f" · data completeness {r['data_completeness']:.0%}")
            st.markdown(f"**Score explanation:** {r['explanation']}")
            if txt(r.get("mechanism_of_action"), ""):
                st.markdown(f"**Curated mechanism (ChEMBL):** {r['mechanism_of_action']}")
            st.markdown(f"**Max development phase (any indication):** "
                        f"{'unknown/preclinical' if pd.isna(r.get('max_phase')) else int(r['max_phase'])}"
                        f" · **for this condition:** {txt(r.get('stage_for_this_condition'), 'none recorded')}")
            if txt(r.get("other_disease_targets"), ""):
                st.markdown(f"**Other examined targets with data:** {r['other_disease_targets']}")
            st.markdown(f"**Known limitations:** {r['limitations']}")
            if RDKIT_AVAILABLE and pd.notna(r.get("qed")):
                st.markdown(badge("Computed", "predicted") + f" MW {r['mol_weight']:.0f} · cLogP {r['clogp']:.2f} · "
                            f"TPSA {r['tpsa']:.0f} · HBD {int(r['hbd'])} · HBA {int(r['hba'])} · QED {r['qed']:.2f} · "
                            f"PAINS alerts {int(r['pains_alerts'])}", unsafe_allow_html=True)
        st.markdown("#### Literature novelty check (Europe PMC)")
        lit = (res.literature.get("compounds") or {}).get(mid)
        if lit is None and st.button("Run literature check for this compound"):
            pipe = DiscoveryPipeline(SETTINGS)
            lit = pipe.compound_literature(r, res.literature.get("condition_terms") or condition_terms(d["name"]))
            res.literature.setdefault("compounds", {})[mid] = lit
        if lit:
            st.markdown(f"**{lit.get('hit_count')}** papers co-mention this compound and the condition → "
                        f"**{lit.get('novelty')}**. Query: `{lit.get('query')}`")
            st.caption("Zero hits does not prove novelty (synonyms, code names, patents, conference abstracts may be "
                       "missed). Many hits does not prove efficacy — read the papers.")
            for p in lit.get("papers", []):
                st.markdown(f"- [{p['title']}]({p['url']}) — {p.get('journal')}, {p.get('year')}")
        st.markdown("#### Measurements")
        acts = res.activities[(res.activities["molecule_chembl_id"] == mid)]
        if not acts.empty:
            acts = acts.assign(assay_link=acts["assay_chembl_id"].map(assay_url),
                               document_link=acts["document_chembl_id"].map(document_url))
            st.dataframe(acts[["target_symbol", "standard_type", "standard_relation", "standard_value",
                               "standard_units", "pchembl_value", "assay_type", "assay_description",
                               "document_year", "assay_link", "document_link"]],
                         use_container_width=True, hide_index=True, column_config={
                             "assay_link": st.column_config.LinkColumn("Assay", display_text="assay"),
                             "document_link": st.column_config.LinkColumn("Source", display_text="publication")})
        else:
            st.caption("No validated measurements for this compound.")
        ex = res.excluded[res.excluded["molecule_chembl_id"] == mid] if not res.excluded.empty else res.excluded
        if not ex.empty:
            st.caption(f"{len(ex)} measurement(s) excluded by validation:")
            st.dataframe(ex, hide_index=True, use_container_width=True)

# ================================================================== Compare
with tabs[4]:
    if ranked.empty:
        st.info("No candidates.")
    else:
        names = dict(zip(ranked["display_name"] + " (" + ranked["molecule_chembl_id"] + ")",
                         ranked["molecule_chembl_id"]))
        sel = st.multiselect("Choose 2–6 candidates", list(names), default=list(names)[:3], max_selections=6)
        ids = [names[s] for s in sel]
        sub = ranked.set_index("molecule_chembl_id").loc[ids].reset_index()
        if len(sub) >= 2:
            cols = st.columns(len(sub))
            for c, (_, r) in zip(cols, sub.iterrows()):
                svg = mol_svg(r.get("smiles"), 240, 180) if isinstance(r.get("smiles"), str) else None
                if svg:
                    c.image(svg, use_container_width=True)
                c.markdown(f"**{r['display_name']}**  \n#{r['rank']} · {r['target_symbol']}")
            props = ["target_symbol", "median_pchembl", "n_measurements", "n_documents", "max_phase", "score",
                     "confidence", "mol_weight", "clogp", "tpsa", "hbd", "hba", "qed", "lipinski_violations",
                     "pains_alerts", "literature_novelty"]
            st.dataframe(sub.set_index("display_name")[[p for p in props if p in sub]].T.map(txt),
                         use_container_width=True)
            comp = sub[["display_name"] + [f"c_{k}" for k in COMPONENTS]].melt("display_name", var_name="component")
            comp["component"] = comp["component"].str[2:].map(COMPONENT_LABELS)
            fig = px.bar(comp, x="component", y="value", color="display_name", barmode="group",
                         color_discrete_sequence=SERIES, labels={"value": "Component value (0–1)", "component": ""})
            st.plotly_chart(_layout(fig.update_layout(title="Score components (missing = absent bar)"), 380),
                            use_container_width=True)
            if RDKIT_AVAILABLE:
                sim = tanimoto_matrix(sub["smiles"].fillna("").tolist())
                fig = px.imshow(sim, x=sub["display_name"], y=sub["display_name"], zmin=0, zmax=1,
                                color_continuous_scale=["#f4f8fd", "#2a78d6", "#0d3c73"], text_auto=".2f")
                st.plotly_chart(_layout(fig.update_layout(title="Structural similarity (Tanimoto, Morgan r=2)"), 380),
                                use_container_width=True)

# ================================================================== AI analysis
with tabs[5]:
    st.markdown(badge("AI", "ai") + " The synthesis below interprets retrieved evidence. It is **not** evidence "
                "itself; identifiers it cites are automatically checked against the evidence packet.",
                unsafe_allow_html=True)
    engine = (f"LLM: {SETTINGS.llm_provider} / {SETTINGS.llm_model}" if SETTINGS.llm_provider
              else "No LLM key configured → deterministic rule-based synthesis")
    st.caption(engine)
    question = st.text_area("Research question (optional)", placeholder="e.g. Which hypothesis is most suitable "
                            "for local delivery after abdominal surgery to prevent adhesions?")
    if st.button("Generate analysis", type="primary"):
        with st.spinner("Synthesising evidence…"):
            st.session_state["ai"] = analyse(res, ranked, question or None, SETTINGS)
    ai = st.session_state.get("ai")
    if ai:
        st.caption(f"Engine: {ai['engine']}")
        if ai["unverified_ids"]:
            st.error("Identifiers not found in the evidence packet (possible hallucination): "
                     + ", ".join(ai["unverified_ids"]))
        st.markdown(ai["text"])
        with st.expander("Evidence packet sent to the model"):
            st.json(ai["packet"])

# ================================================================== Validation
with tabs[6]:
    st.subheader("1 · Ranking vs. baselines (retrospective)")
    st.caption("Positives = compounds Open Targets lists as drugs/clinical candidates for this condition. The "
               "evaluated composite excludes clinical phase to avoid label leakage.")
    if not res.candidates.empty:
        ev = evaluate_rankings(res.candidates, res.clinical_candidates)
        (st.success if "beats" in ev["summary"] and "NOT" not in ev["summary"] else st.warning)(ev["summary"])
        if not ev["table"].empty:
            st.dataframe(ev["table"], hide_index=True, use_container_width=True)
            fig = px.bar(ev["table"], x="average_precision", y="method", orientation="h",
                         color_discrete_sequence=[SERIES[0]], labels={"method": "", "average_precision": "Average precision"})
            prev = ev["n_pos"] / len(res.candidates)
            fig.add_vline(x=prev, line_dash="dot", annotation_text="random expectation",
                          annotation_position="bottom right")
            st.plotly_chart(_layout(fig, 320), use_container_width=True)
    if not res.clinical_candidates.empty:
        with st.expander(f"Clinical candidates for this condition ({len(res.clinical_candidates)}, Open Targets)"):
            st.dataframe(res.clinical_candidates, hide_index=True, use_container_width=True)

    st.subheader("2 · QSAR model with leakage-safe evaluation")
    st.markdown(badge("Predicted", "predicted") + " Random-forest on Morgan fingerprints; molecules deduplicated "
                "before splitting; scaffold-grouped CV; compared with mean and 1-NN baselines.",
                unsafe_allow_html=True)
    if not res.activities.empty:
        tgt = st.selectbox("Target", sorted(res.activities["target_symbol"].unique()))
        if st.button("Train & evaluate"):
            other = ranked[ranked["target_symbol"] != tgt][["molecule_chembl_id", "display_name", "smiles"]].head(30)
            with st.spinner("Cross-validating…"):
                out = evaluate_and_predict(res.activities, tgt, other)
            (st.success if out.get("beats_baselines") else st.warning)(out["message"])
            if out.get("ok"):
                st.dataframe(out["table"], hide_index=True, use_container_width=True)
                if "predictions" in out:
                    st.markdown(f"**Predicted activity at {tgt}** for top candidates whose primary target differs "
                                "(cross-target hypotheses). " + badge("COMPUTATIONAL PREDICTION", "predicted"),
                                unsafe_allow_html=True)
                    if not out.get("beats_baselines"):
                        st.caption("The model did not beat baselines on unseen scaffolds — treat these numbers as "
                                   "uninformative.")
                    st.dataframe(out["predictions"].drop(columns=["smiles"]), hide_index=True, use_container_width=True)

    st.subheader("3 · Data validation log")
    if not res.excluded.empty:
        st.dataframe(res.excluded["reason"].value_counts().rename("records").reset_index(), hide_index=True)
        with st.expander("All excluded records"):
            st.dataframe(res.excluded, hide_index=True, use_container_width=True)
    else:
        st.caption("No records excluded.")
    st.subheader("4 · Missing data")
    if not ranked.empty:
        miss = pd.DataFrame({COMPONENT_LABELS[k]: [ranked[f"c_{k}"].isna().mean()] for k in COMPONENTS}).T
        miss.columns = ["fraction missing"]
        st.dataframe(miss.style.format("{:.0%}"), use_container_width=True)

# ================================================================== Export
with tabs[7]:
    if ranked.empty:
        st.info("Nothing to export.")
    else:
        exp = export_table(ranked)
        c = st.columns(4)
        c[0].download_button("Candidates (CSV)", exp.to_csv(index=False), f"{d['id']}_candidates.csv", "text/csv")
        c[1].download_button("Full result (JSON)", json.dumps(res.to_dict(), default=str),
                             f"{d['id']}_result.json", "application/json")
        ev = evaluate_rankings(res.candidates, res.clinical_candidates)
        md = markdown_report(res, ranked, weights, ev, st.session_state.get("ai"))
        c[2].download_button("Research report (Markdown)", md, f"{d['id']}_report.md", "text/markdown")
        c[3].download_button("Research report (HTML)", html_report(md, f"{d['name']} report"),
                             f"{d['id']}_report.html", "text/html")
        st.caption("Run the AI analysis first to include it in the report.")
        with st.expander("Report preview"):
            st.markdown(md)
