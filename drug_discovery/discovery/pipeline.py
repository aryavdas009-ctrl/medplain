"""Reproducible discovery pipeline: disease -> targets -> measured compounds -> ranked candidates.

Run from the CLI (``python scripts/run_pipeline.py --disease EFO_0006890``) or
from the Streamlit app. Each run stores its inputs, settings, software versions
and per-request provenance so results can be audited and reproduced.
"""
from __future__ import annotations

import gzip
import json
import logging
import platform
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import __version__
from .chemistry import RDKIT_AVAILABLE, add_descriptors, inchikey
from .config import RUNS_DIR, SNAPSHOT_DIR, Settings, load_settings
from .http import HttpClient, SourceUnavailable
from .literature import compound_condition_literature, condition_terms, target_condition_literature
from .ranking import DEFAULT_WEIGHTS, compute_components, score
from .sources.bindingdb import BindingDBClient
from .sources.chembl import ChEMBLClient
from .sources.europepmc import EuropePMCClient
from .sources.opentargets import DATATYPE_LABELS, OpenTargetsClient, evidence_url
from .sources.pubchem import PubChemClient
from .validation import validate_activities, validate_candidates

log = logging.getLogger("discovery.pipeline")
Progress = Callable[[float, str], None]


@dataclass
class DiscoveryResult:
    disease: dict
    targets: pd.DataFrame
    activities: pd.DataFrame
    excluded: pd.DataFrame
    candidates: pd.DataFrame          # one row per molecule, with components (unscored)
    clinical_candidates: pd.DataFrame  # Open Targets drugs/clinical candidates for the disease
    literature: dict = field(default_factory=dict)  # {"targets": {...}, "compounds": {...}}
    metadata: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    # ---------------------------------------------------------------- persistence
    _TABLES = ("targets", "activities", "excluded", "candidates", "clinical_candidates")

    def to_dict(self) -> dict:
        d = {t: json.loads(getattr(self, t).to_json(orient="records")) for t in self._TABLES}
        d.update(disease=self.disease, literature=self.literature, metadata=self.metadata, warnings=self.warnings)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "DiscoveryResult":
        tables = {t: pd.DataFrame(d.get(t, [])) for t in cls._TABLES}
        return cls(disease=d["disease"], literature=d.get("literature", {}), metadata=d.get("metadata", {}),
                   warnings=d.get("warnings", []), **tables)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, default=str)
        return path

    @classmethod
    def load(cls, path: Path) -> "DiscoveryResult":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


def snapshot_path(disease_id: str) -> Path:
    return SNAPSHOT_DIR / f"{disease_id}.json.gz"


def available_snapshots() -> list[str]:
    return sorted(p.name.replace(".json.gz", "") for p in SNAPSHOT_DIR.glob("*.json.gz"))


class DiscoveryPipeline:
    def __init__(self, settings: Settings | None = None, http: HttpClient | None = None):
        self.settings = settings or load_settings()
        self.http = http or HttpClient(self.settings)
        self.ot = OpenTargetsClient(self.http)
        self.chembl = ChEMBLClient(self.http)
        self.pubchem = PubChemClient(self.http)
        self.bindingdb = BindingDBClient(self.http)
        self.epmc = EuropePMCClient(self.http)

    # ===================================================================== main
    def run(self, disease_id: str, extra_target_symbols: list[str] | None = None,
            max_targets: int | None = None, shortlist_per_target: int = 60,
            use_bindingdb: bool = True, literature_top_k: int | None = None,
            progress: Progress | None = None) -> DiscoveryResult:
        p = progress or (lambda f, m: log.info("[%3.0f%%] %s", f * 100, m))
        warnings: list[str] = []
        started = _now()
        max_targets = max_targets or self.settings.max_targets
        literature_top_k = self.settings.top_candidates_for_literature if literature_top_k is None else literature_top_k

        # 1. Disease and targets ------------------------------------------------
        p(0.02, "Retrieving disease-target associations from Open Targets")
        disease = self.ot.disease_targets(disease_id, size=max(50, max_targets * 4))
        targets = self._select_targets(disease, max_targets, extra_target_symbols or [], warnings)
        cond_terms = condition_terms(disease["name"])

        # 2. Measured bioactivity per target ----------------------------------------
        all_acts, all_excl, mech_rows = [], [], []
        for i, t in enumerate(targets):
            p(0.05 + 0.55 * i / max(1, len(targets)), f"ChEMBL bioactivity for {t['symbol']}")
            try:
                acts, excl, mechs, chembl_ids = self._target_activities(t, shortlist_per_target)
            except SourceUnavailable as exc:
                warnings.append(f"ChEMBL unavailable for {t['symbol']}: {exc}")
                t["chembl_target_id"] = None
                continue
            t["chembl_target_id"] = ",".join(chembl_ids) if chembl_ids else None
            t["n_activities"] = len(acts)
            t["n_compounds"] = acts["molecule_chembl_id"].nunique() if not acts.empty else 0
            all_acts.append(acts)
            all_excl.append(excl)
            mech_rows.append(mechs)
        tdf = pd.DataFrame(targets)
        activities = pd.concat(all_acts, ignore_index=True) if all_acts else pd.DataFrame()
        excluded = pd.concat(all_excl, ignore_index=True) if all_excl else pd.DataFrame()
        mechanisms = pd.concat(mech_rows, ignore_index=True) if mech_rows else pd.DataFrame()

        # 3. Aggregate to candidates ---------------------------------------------------
        p(0.62, "Aggregating measurements into candidates")
        candidates = aggregate_candidates(activities, tdf, mechanisms)
        if candidates.empty:
            warnings.append("No compounds with measured activity were found for the selected targets.")

        # 4. Molecule annotations (ChEMBL) + chemistry (RDKit) -------------------------
        if not candidates.empty:
            p(0.66, "Annotating molecules (development phase, structures)")
            try:
                mol = self.chembl.molecules(candidates["molecule_chembl_id"].tolist())
                candidates = candidates.merge(mol, on="molecule_chembl_id", how="left", suffixes=("", "_mol"))
                if "smiles_mol" in candidates:
                    candidates["smiles"] = candidates["smiles"].fillna(candidates.pop("smiles_mol"))
            except SourceUnavailable as exc:
                warnings.append(f"ChEMBL molecule annotation unavailable: {exc}")
            for col in ["pref_name", "max_phase", "molecule_type", "standard_inchi_key",
                        "withdrawn_flag", "black_box_warning", "first_approval"]:
                if col not in candidates:
                    candidates[col] = np.nan
            candidates["display_name"] = candidates["pref_name"].fillna(candidates["molecule_chembl_id"])
            p(0.70, "Computing RDKit descriptors")
            candidates = add_descriptors(candidates, "smiles")
            if not RDKIT_AVAILABLE:
                warnings.append("RDKit not installed: drug-likeness and structure features disabled.")

        # 5. BindingDB corroboration --------------------------------------------------
        candidates["bindingdb_corroborated"] = False
        if use_bindingdb and not candidates.empty:
            p(0.74, "Checking BindingDB for independent measurements")
            candidates = self._corroborate(candidates, tdf, warnings)

        # 6. Clinical candidates for this disease (Open Targets) -----------------------
        p(0.80, "Retrieving clinical candidates for the condition")
        try:
            clinical = pd.DataFrame(self.ot.clinical_candidates(disease_id))
        except (SourceUnavailable, ValueError) as exc:
            clinical = pd.DataFrame()
            warnings.append(f"Open Targets clinical candidates unavailable: {exc}")
        if not candidates.empty:
            stage = dict(zip(clinical.get("chembl_id", []), clinical.get("stage_for_disease", [])))
            candidates["stage_for_this_condition"] = candidates["molecule_chembl_id"].map(stage)
            candidates = compute_components(candidates)
            candidates["limitations"] = [limitations(r) for _, r in candidates.iterrows()]
            candidates["evidence_class"] = [evidence_class(r) for _, r in candidates.iterrows()]

        # 7. Literature ------------------------------------------------------------------
        literature = {"condition_terms": cond_terms, "targets": {}, "compounds": {}}
        for i, t in enumerate(targets):
            p(0.84 + 0.05 * i / max(1, len(targets)), f"Literature for {t['symbol']}")
            literature["targets"][t["symbol"]] = target_condition_literature(
                self.epmc, t["symbol"], t["name"], cond_terms)
        if not candidates.empty and literature_top_k > 0:
            ranked = score(candidates, self.settings.weights or DEFAULT_WEIGHTS, n_draws=50)
            top = ranked.head(literature_top_k)
            for j, (_, r) in enumerate(top.iterrows()):
                p(0.89 + 0.1 * j / max(1, len(top)), f"Literature novelty check: {r['display_name']}")
                literature["compounds"][r["molecule_chembl_id"]] = self.compound_literature(r, cond_terms)
            nov = {k: v.get("novelty") for k, v in literature["compounds"].items()}
            hits = {k: v.get("hit_count") for k, v in literature["compounds"].items()}
            candidates["literature_novelty"] = candidates["molecule_chembl_id"].map(nov).fillna("not checked")
            candidates["literature_hits"] = candidates["molecule_chembl_id"].map(hits)

        problems = validate_candidates(candidates.assign(score=0.5)) if not candidates.empty else []
        warnings.extend(f"Candidate table check: {pr}" for pr in problems)

        p(1.0, "Done")
        meta = {
            "disease_id": disease_id,
            "started_at": started,
            "finished_at": _now(),
            "software_version": __version__,
            "python": platform.python_version(),
            "rdkit_available": RDKIT_AVAILABLE,
            "parameters": {"max_targets": max_targets, "shortlist_per_target": shortlist_per_target,
                           "max_activities_per_target": self.settings.max_activities_per_target,
                           "extra_target_symbols": extra_target_symbols or [], "use_bindingdb": use_bindingdb},
            "provenance_summary": self.http.provenance_summary(),
            "data_mode": _data_mode(self.http),
        }
        return DiscoveryResult(disease={k: v for k, v in disease.items() if k != "targets"}, targets=tdf,
                               activities=activities, excluded=excluded, candidates=candidates,
                               clinical_candidates=clinical, literature=literature, metadata=meta,
                               warnings=warnings)

    # ================================================================== helpers
    def _select_targets(self, disease: dict, max_targets: int, extra: list[str], warnings: list[str]) -> list[dict]:
        pool = [t for t in disease["targets"]
                if (t["association_score"] or 0) >= self.settings.min_association_score
                and t["uniprot_id"] and t["biotype"] == "protein_coding"]
        chosen = pool[:max_targets]
        for t in chosen:
            t["selection"] = "top associated"
        for sym in extra:
            sym = sym.strip().upper()
            if not sym or any(t["symbol"] == sym for t in chosen):
                continue
            match = next((t for t in disease["targets"] if t["symbol"] == sym), None)
            if match is None:
                ens = self.ot.resolve_symbol(sym)
                match = self.ot.target(ens) if ens else None
            if match is None:
                warnings.append(f"Could not resolve user-supplied target symbol '{sym}'.")
                continue
            match["selection"] = "user hypothesis"
            if not match.get("uniprot_id"):
                warnings.append(f"{sym} has no UniProt/Swiss-Prot accession; cannot look up compounds.")
                continue
            chosen.append(match)
        for t in chosen:
            t["evidence_url"] = evidence_url(t["ensembl_id"], disease["id"])
            t["rationale"] = target_rationale(t, disease["name"])
        return chosen

    def _target_activities(self, t: dict, shortlist: int):
        chembl_targets = self.chembl.targets_for_uniprot(t["uniprot_id"])
        ids = [x["target_chembl_id"] for x in chembl_targets]
        acts, mechs = [], []
        for tid in ids:
            a = self.chembl.activities(tid, max_records=self.settings.max_activities_per_target)
            m = self.chembl.mechanisms(tid)
            if not a.empty:
                clean_a, _ = validate_activities(a)
                med = clean_a.groupby("molecule_chembl_id")["pchembl_value"].median().sort_values(ascending=False)
                keep = list(med.index[:shortlist])
                keep += [x for x in m["molecule_chembl_id"] if x not in keep and x in set(a["molecule_chembl_id"])]
                # Fetch the complete measurement set for shortlisted molecules (the first
                # query is ordered by potency and capped, which would bias medians upwards).
                if keep:
                    a = self.chembl.activities(tid, molecule_ids=keep)
            acts.append(a)
            mechs.append(m)
        raw = pd.concat(acts, ignore_index=True) if acts else pd.DataFrame()
        if raw.empty:
            return raw, pd.DataFrame(), pd.concat(mechs) if mechs else pd.DataFrame(), ids
        clean, excl = validate_activities(raw)
        clean = clean.assign(target_symbol=t["symbol"], association_score=t["association_score"])
        excl = excl.assign(target_symbol=t["symbol"])
        mech = pd.concat(mechs, ignore_index=True).assign(target_symbol=t["symbol"]) if mechs else pd.DataFrame()
        return clean, excl, mech, ids

    def _corroborate(self, cands: pd.DataFrame, tdf: pd.DataFrame, warnings: list[str]) -> pd.DataFrame:
        cands = cands.copy()
        key_col = cands["standard_inchi_key"].fillna(cands["smiles"].map(lambda s: inchikey(s) or ""))
        cands["_ik14"] = key_col.astype(str).str[:14]
        any_fail = False
        for _, t in tdf.iterrows():
            bdb = self.bindingdb.ligands(t["uniprot_id"])
            if bdb.empty:
                any_fail = True
                continue
            iks = {(inchikey(s) or "")[:14] for s in bdb["smiles"].dropna()}
            iks.discard("")
            mask = (cands["target_symbol"] == t["symbol"]) & cands["_ik14"].isin(iks)
            cands.loc[mask, "bindingdb_corroborated"] = True
        if any_fail:
            warnings.append("BindingDB returned no data for one or more targets (service outage or no records); "
                            "corroboration component is 0 for those targets.")
        return cands.drop(columns="_ik14")

    def compound_literature(self, row: pd.Series, cond_terms: list[str]) -> dict:
        names = [row.get("pref_name") if isinstance(row.get("pref_name"), str) else None,
                 row["molecule_chembl_id"]]
        res = compound_condition_literature(self.epmc, [n for n in names if n], cond_terms)
        cid = self.pubchem.cid_for_inchikey(row.get("standard_inchi_key")) if isinstance(
            row.get("standard_inchi_key"), str) else None
        res["pubchem_cid"] = cid
        return res


# ====================================================================== pure functions
def aggregate_candidates(acts: pd.DataFrame, targets: pd.DataFrame, mechs: pd.DataFrame) -> pd.DataFrame:
    """One row per molecule; primary target = the disease target with the highest median potency."""
    rows = []
    if not acts.empty:
        g = acts.groupby(["molecule_chembl_id", "target_symbol"])
        per = g.agg(
            smiles=("canonical_smiles", "first"),
            n_measurements=("pchembl_value", "size"),
            n_documents=("document_chembl_id", "nunique"),
            n_assays=("assay_chembl_id", "nunique"),
            median_pchembl=("pchembl_value", "median"),
            max_pchembl=("pchembl_value", "max"),
            sd_pchembl=("pchembl_value", "std"),
            assay_types=("assay_type", lambda s: ",".join(sorted(set(s.dropna())))),
            activity_types=("standard_type", lambda s: ",".join(sorted(set(s.dropna())))),
            first_year=("document_year", "min"),
            last_year=("document_year", "max"),
            documents=("document_chembl_id", lambda s: ",".join(list(dict.fromkeys(s.dropna()))[:8])),
            association_score=("association_score", "first"),
        ).reset_index()
        rows.append(per)
    per = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    # mechanism-only drugs (curated MoA on a disease target, no valid pChEMBL)
    if not mechs.empty:
        assoc = dict(zip(targets["symbol"], targets["association_score"]))
        have = set(zip(per.get("molecule_chembl_id", []), per.get("target_symbol", [])))
        extra = mechs[[(m, t) not in have for m, t in zip(mechs["molecule_chembl_id"], mechs["target_symbol"])]]
        extra = extra.drop_duplicates(["molecule_chembl_id", "target_symbol"])
        if not extra.empty:
            per = pd.concat([per, pd.DataFrame({
                "molecule_chembl_id": extra["molecule_chembl_id"], "target_symbol": extra["target_symbol"],
                "n_measurements": 0, "n_documents": 0, "n_assays": 0,
                "association_score": extra["target_symbol"].map(assoc)})], ignore_index=True)
        moa = mechs.drop_duplicates(["molecule_chembl_id", "target_symbol"]).set_index(
            ["molecule_chembl_id", "target_symbol"])["mechanism_of_action"]
        per["mechanism_of_action"] = [moa.get((m, t)) for m, t in zip(per["molecule_chembl_id"], per["target_symbol"])]
    if per.empty:
        return per
    if "mechanism_of_action" not in per:
        per["mechanism_of_action"] = None

    per["_sort"] = per["median_pchembl"].fillna(-1)
    per = per.sort_values(["molecule_chembl_id", "_sort", "association_score"], ascending=[True, False, False])
    others = per.groupby("molecule_chembl_id").apply(
        lambda d: "; ".join(f"{r.target_symbol} ({r.median_pchembl:.1f})" if pd.notna(r.median_pchembl)
                            else f"{r.target_symbol} (MoA only)" for r in d.iloc[1:].itertuples()),
        include_groups=False)
    best = per.drop_duplicates("molecule_chembl_id").drop(columns="_sort").set_index("molecule_chembl_id")
    best["other_disease_targets"] = others
    best["n_disease_targets"] = per.groupby("molecule_chembl_id").size()
    return best.reset_index()


def target_rationale(t: dict, disease_name: str) -> str:
    """Plain-language, data-derived explanation of why a target is linked to the disease."""
    ds = t.get("datatype_scores") or {}
    lines = []
    if t.get("association_score") is not None:
        lines.append(f"Open Targets overall association with {disease_name}: {t['association_score']:.3f} (0-1, relative).")
    if ds:
        ev = ", ".join(f"{DATATYPE_LABELS.get(k, k)} ({v:.2f})" for k, v in sorted(ds.items(), key=lambda x: -x[1]))
        lines.append(f"Supporting evidence types: {ev}.")
        if set(ds) <= {"literature"}:
            lines.append("Caution: supported by text-mining only (co-mention, not necessarily mechanism).")
        if "genetic_association" in ds:
            lines.append("Human genetic evidence is generally the strongest predictor of clinical success "
                         "(Minikel et al., Nature 2024, doi:10.1038/s41586-024-07316-0).")
    else:
        lines.append("Not in the disease's associated-target list: included as a user-supplied hypothesis.")
    if t.get("sm_tractability"):
        lines.append(f"Small-molecule tractability: {', '.join(t['sm_tractability'][:4])}.")
    pw = sorted({p['top_level'] for p in t.get("pathways", []) if p.get("top_level")})
    if pw:
        lines.append(f"Reactome top-level pathways: {', '.join(pw[:5])}.")
    return " ".join(lines)


def limitations(r: pd.Series) -> str:
    out = []
    n = r.get("n_measurements") or 0
    if n == 0:
        out.append("no potency data (mechanism annotation only)")
    elif n == 1:
        out.append("single measurement")
    if (r.get("n_documents") or 0) == 1:
        out.append("single publication")
    if pd.notna(r.get("sd_pchembl")) and r.get("sd_pchembl") > 1:
        out.append(f"inconsistent measurements (SD {r['sd_pchembl']:.1f} log units)")
    if (r.get("pains_alerts") or 0) > 0:
        out.append(f"PAINS alert ({r.get('pains_names')})")
    if (r.get("lipinski_violations") or 0) >= 2:
        out.append(f"{int(r['lipinski_violations'])} Lipinski violations")
    if _truthy(r.get("withdrawn_flag")):
        out.append("withdrawn drug")
    if _truthy(r.get("black_box_warning")):
        out.append("black-box safety warning")
    if pd.notna(r.get("last_year")) and r["last_year"] < datetime.now().year - 15:
        out.append(f"most recent measurement {int(r['last_year'])}")
    if n and "F" not in str(r.get("assay_types") or ""):
        out.append("no functional-assay data")
    out.append("in vitro target activity only; no fibrosis efficacy evidence implied")
    return "; ".join(out)


def _truthy(v) -> bool:
    return isinstance(v, (bool, np.bool_)) and bool(v)


def evidence_class(r: pd.Series) -> str:
    if (r.get("n_measurements") or 0) == 0:
        return "Curated mechanism only"
    if r.get("bindingdb_corroborated"):
        return "Measured (ChEMBL) + BindingDB record"
    return "Measured (ChEMBL)"


def _data_mode(http: HttpClient) -> str:
    modes = {e.mode for e in http.provenance}
    if "stale-cache" in modes or "failed" in modes:
        return "partial (some sources unavailable; stale cache used where possible)"
    if modes == {"cache"}:
        return "cache"
    return "live" if "live" in modes else "cache"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def save_run(result: DiscoveryResult, root: Path = RUNS_DIR) -> Path:
    """Persist a run (gzip JSON + CSV exports + manifest) for reproducibility."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = root / f"{stamp}_{result.disease['id']}"
    out.mkdir(parents=True, exist_ok=True)
    result.save(out / "result.json.gz")
    for t in DiscoveryResult._TABLES:
        getattr(result, t).to_csv(out / f"{t}.csv", index=False)
    (out / "manifest.json").write_text(json.dumps(result.metadata | {"warnings": result.warnings}, indent=2, default=str))
    return out
