import numpy as np
import pandas as pd

from discovery.ai_analysis import analyse, rule_based_analysis, verify_citations, build_evidence_packet
from discovery.config import Settings
from discovery.pipeline import DiscoveryPipeline, DiscoveryResult, aggregate_candidates, limitations
from discovery.ranking import score
from discovery.report import export_table, markdown_report
from conftest import SMILES, make_activities


class FakeOT:
    def disease_targets(self, did, size=50):
        return {"id": did, "name": "fibrosis", "description": "test", "n_associated_targets": 2, "targets": [
            {"ensembl_id": "ENSG1", "symbol": "TGFBR1", "name": "TGF-beta receptor 1", "biotype": "protein_coding",
             "uniprot_id": "P36897", "function": "", "association_score": 0.4,
             "datatype_scores": {"literature": 0.3, "genetic_association": 0.2}, "sm_tractability": ["Approved Drug"],
             "ab_tractability": [], "pathways": [{"name": "Signaling by TGF-beta", "id": "R-HSA-1", "top_level": "Signal Transduction"}]},
            {"ensembl_id": "ENSG2", "symbol": "MTX", "name": "no protein", "biotype": "protein_coding",
             "uniprot_id": None, "function": "", "association_score": 0.3, "datatype_scores": {}, "sm_tractability": [],
             "ab_tractability": [], "pathways": []}]}

    def clinical_candidates(self, did):
        return [{"chembl_id": "CHEMBL1256391", "name": "PIRFENIDONE", "drug_type": "Small molecule",
                 "stage_for_disease": "APPROVAL", "max_stage_any": "APPROVAL", "mechanisms": "", "target_symbols": []}]


class FakeChEMBL:
    def targets_for_uniprot(self, acc):
        return [{"target_chembl_id": "CHEMBL4439"}]

    def activities(self, tid, max_records=1500, molecule_ids=None):
        rows, aid = [], 0
        for mid, smi in SMILES.items():
            if molecule_ids and mid not in molecule_ids:
                continue
            for p in (6.5, 7.0):
                aid += 1
                rows.append({"activity_id": aid, "molecule_chembl_id": mid, "canonical_smiles": smi,
                             "pchembl_value": p, "document_chembl_id": f"D{aid}"})
        return make_activities(rows)

    def mechanisms(self, tid):
        return pd.DataFrame({"molecule_chembl_id": ["CHEMBL1256391"], "mechanism_of_action": ["test MoA"],
                             "action_type": ["INHIBITOR"], "max_phase": [4]})

    def molecules(self, ids):
        return pd.DataFrame({"molecule_chembl_id": ids, "pref_name": [f"NAME_{i}" for i in ids],
                             "max_phase": 4.0, "standard_inchi_key": None, "smiles": None})


class FakeEPMC:
    def search(self, q, page_size=5):
        return {"query": q, "hit_count": 0, "papers": []}


class FakePubChem:
    def cid_for_inchikey(self, ik):
        return None


def fake_pipeline(tmp_path):
    from discovery.http import HttpClient
    s = Settings(max_targets=5, min_association_score=0.05, weights={})
    pipe = DiscoveryPipeline(s, HttpClient(s, cache_dir=tmp_path))
    pipe.ot, pipe.chembl, pipe.epmc, pipe.pubchem = FakeOT(), FakeChEMBL(), FakeEPMC(), FakePubChem()
    return pipe


def test_full_pipeline_offline_with_fakes(tmp_path):
    res = fake_pipeline(tmp_path).run("EFO_0006890", use_bindingdb=False, literature_top_k=3)
    assert list(res.targets["symbol"]) == ["TGFBR1"]  # target without UniProt is skipped
    assert len(res.candidates) == len(SMILES)
    assert res.candidates["molecule_chembl_id"].is_unique
    pirf = res.candidates.set_index("molecule_chembl_id").loc["CHEMBL1256391"]
    assert pirf["stage_for_this_condition"] == "APPROVAL"
    assert pirf["mechanism_of_action"] == "test MoA"
    assert "in vitro target activity only" in pirf["limitations"]
    assert (res.candidates["literature_novelty"] != "").all()
    # round-trip persistence
    path = res.save(tmp_path / "r.json.gz")
    back = DiscoveryResult.load(path)
    assert len(back.candidates) == len(res.candidates)
    ranked = score(back.candidates)
    md = markdown_report(back, ranked, {"potency": 1.0})
    assert "nothing here shows that any compound treats fibrosis" in md
    assert "TGFBR1" in md
    assert export_table(ranked)["chembl_url"].str.startswith("https://www.ebi.ac.uk/chembl").all()

    ai = analyse(back, ranked, settings=Settings())  # no LLM provider -> deterministic
    assert ai["engine"].startswith("rule-based")
    for h in ["## Evidence summary", "## Competing hypotheses", "## Research gaps", "## Uncertainty"]:
        assert h in ai["text"]


def test_mechanism_only_compounds_are_kept_with_missing_potency():
    acts = make_activities([{"activity_id": 1, "molecule_chembl_id": "CHEMBL25", "canonical_smiles": SMILES["CHEMBL25"],
                             "target_symbol": "T"}]).assign(target_symbol="T", association_score=0.2)
    targets = pd.DataFrame({"symbol": ["T"], "association_score": [0.2]})
    mechs = pd.DataFrame({"molecule_chembl_id": ["CHEMBL999"], "mechanism_of_action": ["antibody"],
                          "action_type": ["INHIBITOR"], "max_phase": [2], "target_symbol": ["T"]})
    c = aggregate_candidates(acts, targets, mechs).set_index("molecule_chembl_id")
    assert np.isnan(c.loc["CHEMBL999", "median_pchembl"])
    assert c.loc["CHEMBL999", "n_measurements"] == 0
    assert "no potency data" in limitations(c.loc["CHEMBL999"])


def test_primary_target_is_most_potent():
    acts = make_activities([
        {"activity_id": 1, "molecule_chembl_id": "CHEMBL25", "canonical_smiles": "CCO", "pchembl_value": 6},
        {"activity_id": 2, "molecule_chembl_id": "CHEMBL25", "canonical_smiles": "CCO", "pchembl_value": 8},
    ]).assign(target_symbol=["A", "B"], association_score=[0.5, 0.1])
    c = aggregate_candidates(acts, pd.DataFrame({"symbol": ["A", "B"], "association_score": [0.5, 0.1]}), pd.DataFrame())
    assert c.iloc[0]["target_symbol"] == "B"
    assert "A (6.0)" in c.iloc[0]["other_disease_targets"]
    assert c.iloc[0]["n_disease_targets"] == 2


def test_citation_verifier_flags_unknown_ids():
    packet = {"top_candidates": [{"chembl_id": "CHEMBL25", "papers": [{"pmid": "123456"}]}]}
    text = "CHEMBL25 is supported (PMID: 123456) but CHEMBL99999 and PMID 7654321 are invented."
    assert verify_citations(text, packet) == ["7654321", "CHEMBL99999"]


def test_rule_based_handles_empty_packet():
    txt = rule_based_analysis({"condition": {"name": "x"}, "targets": [], "top_candidates": [],
                               "clinical_candidates_for_condition": [], "pipeline_warnings": []})
    assert "No compounds" in txt


def test_missing_stage_is_not_reported_as_clinical(tmp_path):
    res = fake_pipeline(tmp_path).run("EFO_0006890", use_bindingdb=False, literature_top_k=0)
    ranked = score(res.candidates)
    packet = build_evidence_packet(res, ranked, top_n=10)
    staged = [c["chembl_id"] for c in packet["top_candidates"] if c["stage_for_this_condition"]]
    assert staged == ["CHEMBL1256391"]  # only the compound Open Targets actually lists
    assert "Already in clinical development for this condition (i.e. not novel): NAME_CHEMBL1256391 [APPROVAL]" \
        in rule_based_analysis(packet)
