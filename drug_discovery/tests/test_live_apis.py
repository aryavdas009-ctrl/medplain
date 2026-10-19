"""Live smoke tests against the public APIs. Run with:  pytest -m network"""
import pytest

from discovery.http import HttpClient
from discovery.sources.chembl import ChEMBLClient
from discovery.sources.europepmc import EuropePMCClient
from discovery.sources.opentargets import OpenTargetsClient

pytestmark = pytest.mark.network


@pytest.fixture(scope="module")
def http(tmp_path_factory):
    return HttpClient(cache_dir=tmp_path_factory.mktemp("cache"))


def test_opentargets_disease_and_symbol(http):
    ot = OpenTargetsClient(http)
    d = ot.disease_targets("EFO_0006890", size=5)
    assert d["name"] == "fibrosis" and len(d["targets"]) == 5
    assert ot.resolve_symbol("TGFBR1") == "ENSG00000106799"


def test_chembl_tgfbr1(http):
    ch = ChEMBLClient(http)
    t = ch.targets_for_uniprot("P36897")
    assert "CHEMBL4439" in [x["target_chembl_id"] for x in t]
    acts = ch.activities("CHEMBL4439", max_records=20)
    assert len(acts) == 20 and acts["pchembl_value"].notna().all()


def test_europepmc(http):
    r = EuropePMCClient(http).search('"pirfenidone" AND ("pulmonary fibrosis")', 2)
    assert r["hit_count"] > 100 and r["papers"]
