# FibroDiscover: evidence-first drug-discovery prioritisation

FibroDiscover is an AI-assisted research prototype. It finds and ranks **testable therapeutic hypotheses** for
**post-surgical fibrosis and tissue regeneration**, and it works for any disease in Open Targets.

It pulls *real* records from public databases, validates them, and ranks compounds with a transparent and
adjustable formula that includes uncertainty intervals. It checks that ranking against baselines and reports
negative results honestly.

> **What this tool is not.** In-vitro potency, rankings, ML predictions and LLM summaries are **hypotheses**.
> None of them shows that a compound treats fibrosis. Every candidate still needs the experiments listed in
> the AI-analysis tab and the report.

---

## Quick start

```bash
cd drug_discovery
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # optional: add an LLM key
streamlit run app.py                                   # opens http://localhost:8501
```

In the sidebar:

1. Pick a condition: *fibrosis*, *keloid* or *idiopathic pulmonary fibrosis*. You can also choose **Search Open Targets…**.
2. Press **▶ Run live** to query the APIs. The first run takes about 1–4 minutes. After that, responses are cached for 7 days.
   You can instead press **📦 Snapshot** to load bundled real data instantly, with no network needed.
3. Move the **ranking weights** sliders. The ranking, uncertainty intervals and explanations update immediately.

Command-line run (reproducible; saves to `data/runs/<timestamp>_<disease>/`):

```bash
python scripts/run_pipeline.py --disease EFO_0006890 --targets TGFBR1,LOXL2 --max-targets 8
```

Tests:

```bash
pytest                 # 35 offline unit/integration/UI tests (no network)
pytest -m network      # live smoke tests against Open Targets, ChEMBL, Europe PMC
```

## Features

| Area | What it does |
|---|---|
| **Disease → targets** | Gets the disease's associated targets from Open Targets. For each target it shows the evidence-type breakdown (genetics, literature, animal models…), Reactome pathways, tractability and UniProt function. It writes a data-derived rationale for each target and links to the Open Targets evidence page and Europe PMC papers. You can add your own hypothesis targets by gene symbol. |
| **Candidates** | Fetches measured dose-response activities (pChEMBL) and curated drug mechanisms from ChEMBL for each target. It checks for an independent record in BindingDB (matched by InChIKey) and adds development phase. It also marks compounds Open Targets already lists as clinical candidates *for this condition*, because those are not novel. |
| **Ranking** | A weighted sum of five components, each between 0 and 1, with weights you can adjust. Uncertainty comes from a Monte-Carlo run over measurement noise and weight perturbation, and is shown as 90% intervals for both score and rank. Each candidate gets a per-component explanation, a confidence label, a data-completeness value and a list of known limitations. |
| **Chemistry (RDKit)** | Computes MW, cLogP, TPSA, HBD/HBA, rotatable bonds, QED and Lipinski violations. Runs PAINS alerts. Draws 2-D structures, computes Morgan/Tanimoto similarity and Murcko scaffolds. |
| **AI analysis** | Uses Claude (or any OpenRouter model) on a structured *evidence packet*. The output is an evidence summary, competing hypotheses, research gaps, uncertainty and the experiments needed. A **citation checker** flags any ChEMBL ID or PMID that is not in the packet. With no key, a deterministic rule-based synthesis is produced instead. |
| **Literature novelty** | Searches Europe PMC for co-mentions of compound and condition and labels the result "no co-mention found", "sparse" or "established". It also lists the top-cited papers for each target and condition. |
| **Validation** | (1) Evaluates the ranking retrospectively against baselines. (2) Builds a leakage-safe QSAR model. (3) Logs every excluded record with the reason. (4) Reports how much data is missing for each component. |
| **Export** | Candidates as CSV, the full result as JSON, and a research report in Markdown and HTML that includes methods, limitations, evaluation, AI synthesis and provenance. |

### Measured vs. computed vs. AI: kept separate

* **Measured**: pChEMBL values and ChEMBL mechanism annotations, with assay and publication links. Only these
  feed the *potency* component.
* **Computed**: RDKit descriptors, QED, PAINS, similarity, scores and intervals.
* **Predicted**: QSAR outputs. These are labelled `COMPUTATIONAL PREDICTION`, carry an applicability-domain
  flag, and are never mixed into the measured columns or the default ranking.
* **AI**: LLM text. It is labelled as interpretation, and its citations are checked.

## Ranking method

Score = Σ wₖ·cₖ. The weights are normalised to sum to 1. The defaults live in `config/default.toml`.

| Component | Definition | Default w |
|---|---|---|
| Target association | Open Targets association score of the compound's best disease target, divided by the maximum among the examined targets | 0.30 |
| Potency (measured) | Median pChEMBL mapped linearly, 5 (10 µM) → 0 up to 9 (1 nM) → 1 | 0.25 |
| Evidence quality | 0.5·replication (independent publications, saturating at 5) + 0.3·consistency (1 − SD/1.5; a single measurement counts as 0.5) + 0.2·BindingDB corroboration | 0.20 |
| Clinical maturity | ChEMBL max phase / 4, for any indication. This captures repurposing value. Set it to 0 to look for novel chemistry | 0.15 |
| Drug-likeness (computed) | QED, halved if any PAINS alert is present | 0.10 |

**Missing data** counts as 0 in the point score, which is conservative. In the Monte-Carlo run it is sampled
from U(0,1), so missing data **widens** a candidate's interval rather than quietly moving the score. Potency
noise for a single measurement is assumed to be 0.6 log units, based on the inter-lab variability of public
IC50 data (Kalliokoski et al., *PLoS ONE* 2013).

## Scientific validation and leakage control

* **Ranking vs. baselines**: The positives are compounds that Open Targets lists as drugs or clinical candidates for the condition.
  The composite is compared with potency-only, association-only, QED-only, **publication-count (popularity)** and
  random baselines, using AP with bootstrap CIs, ROC-AUC, precision@k, enrichment@k and a permutation p-value.
  * The **clinical-phase component is excluded** from the evaluated composite, because it would leak the label.
    The leaky version is shown only as a flagged reference.
  * If the composite does not beat popularity, the app says so plainly as a **negative result**. It did happen in our
    fibrosis test run, where 3 positives among 150 compounds is too few to draw a conclusion.
  * If there are fewer than 3 positives, the evaluation is declared not meaningful instead of being reported.
* **QSAR**:
  * Measurements are deduplicated to one value per molecule *before* splitting.
  * Cross-validation is grouped by Bemis-Murcko scaffold. A random-split CV is shown next to it only to illustrate how optimistic random splits are.
  * The model is compared with mean and 1-nearest-neighbour baselines.
  * Each prediction carries an applicability-domain flag (nearest training Tanimoto ≥ 0.35).
* **Data validation** (`discovery/validation.py`) excludes, and logs, records that have:
  * invalid IDs;
  * pChEMBL outside 1–14;
  * censored values (`>`/`<`);
  * a ChEMBL curator `data_validity_comment`;
  * potential duplicate publications;
  * unparseable SMILES;
  * duplicate records.

## Data sources and their limitations

| Source | Used for | Limitations |
|---|---|---|
| [Open Targets Platform](https://platform.opentargets.org) GraphQL | disease search, target associations, pathways, tractability, clinical candidates | Association scores are *relative* evidence-integration scores, not probabilities. Literature evidence can be co-mention only. **No ontology term exists for post-surgical fibrosis or adhesions**, so the broader parent "fibrosis" (EFO_0006890) is used as a proxy. The schema changes between releases; queries were validated in Oct 2026. |
| [ChEMBL](https://www.ebi.ac.uk/chembl) REST | measured activities, mechanisms, development phase | Values from different assays and labs are not strictly comparable. Activities are capped per target, and the most potent are fetched first, followed by complete measurement sets for the shortlisted molecules. The API can be slow. |
| [BindingDB](https://www.bindingdb.org) REST | independent corroboration | Intermittently unavailable, in which case the pipeline continues and records a warning. Many records are shared with ChEMBL, so agreement is only partly independent. |
| [PubChem](https://pubchem.ncbi.nlm.nih.gov) PUG-REST | CID cross-references | Rate-limited to 5 requests/s, so lookups are made only for top candidates. |
| [Europe PMC](https://europepmc.org) REST | citations, novelty check | Keyword co-occurrence is a coarse signal. **Zero hits does not prove novelty**: synonyms, code names, patents and conference abstracts can be missed. |

**Graceful fallback.** Every request goes through `discovery/http.py`, which handles failures in this order:

1. Retries with exponential back-off.
2. Uses the on-disk cache (`data/cache/`, 7-day TTL).
3. Uses the *stale* cache, with a warning.
4. Raises `SourceUnavailable`.

The pipeline treats optional sources (BindingDB, PubChem, Europe PMC, clinical candidates) as non-fatal. If a
live run fails completely, the app loads the bundled **snapshot** in `data/snapshots/`, which holds real data
retrieved by `scripts/run_pipeline.py --snapshot`. The data mode (live / cache / partial) and a per-source
provenance summary appear in the app and in every report. Set `DD_OFFLINE=1` to force cache and snapshot only.

## Configuration and secrets

* `config/default.toml` holds the pipeline limits, HTTP settings, default ranking weights and preset conditions.
* `.env` (copy it from `.env.example`; it is git-ignored) holds optional keys and options:
  * `ANTHROPIC_API_KEY`, or `OPENROUTER_API_KEY` with `DD_LLM_PROVIDER=openrouter`;
  * `DD_LLM_MODEL`;
  * `DD_CONTACT_EMAIL`, which is added to the User-Agent as API etiquette;
  * `DD_OFFLINE`;
  * `DD_MAX_TARGETS`.
* Keys are read only from environment variables. They are never logged or written to reports.

## Project structure

```
drug_discovery/
├── app.py                     # Streamlit dashboard (8 tabs)
├── requirements.txt  pyproject.toml  .env.example  .gitignore
├── .streamlit/config.toml     # theme
├── config/default.toml        # settings, weights, preset conditions
├── discovery/
│   ├── config.py              # settings + env overrides
│   ├── logging_setup.py       # console + rotating file log (logs/)
│   ├── http.py                # retries, disk cache, stale fallback, provenance
│   ├── sources/
│   │   ├── opentargets.py     # GraphQL: diseases, targets, clinical candidates
│   │   ├── chembl.py          # activities, mechanisms, molecules
│   │   ├── bindingdb.py       # corroborating affinities
│   │   ├── pubchem.py         # CIDs / synonyms
│   │   └── europepmc.py       # literature search
│   ├── validation.py          # record-level validation with exclusion log
│   ├── chemistry.py           # RDKit descriptors, PAINS, fingerprints, scaffolds, SVG
│   ├── ranking.py             # transparent scoring + Monte-Carlo uncertainty
│   ├── evaluation.py          # ranking vs baselines, leakage control
│   ├── ml.py                  # scaffold-split QSAR with baselines + applicability domain
│   ├── literature.py          # novelty classification
│   ├── ai_analysis.py         # evidence packet, LLM call, citation checker, rule-based fallback
│   ├── pipeline.py            # orchestration, aggregation, persistence, snapshots
│   └── report.py              # CSV/JSON/Markdown/HTML exports
├── scripts/run_pipeline.py    # reproducible CLI run
├── data/snapshots/            # bundled real-data snapshots (offline fallback)
└── tests/                     # pytest suite (+ live tests marked `network`)
```

## Suggested next steps

1. Add more fibrosis-specific evidence: GEO/ArrayExpress signatures from surgical scar or adhesion tissue, and
   connectivity-map reversal scores, kept clearly separate as *predicted*.
2. Add a target-safety tab using Open Targets `safetyLiabilities`, plus wound-healing risk flags.
3. Add selectivity profiling with ChEMBL off-target activity.
4. Run prospective validation: freeze a ranking, then test the top and bottom candidates in a TGF-β1-induced
   fibroblast-to-myofibroblast assay. This is the only real test of the method.
