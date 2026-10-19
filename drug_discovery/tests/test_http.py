import json
import os
import time

import pytest
import requests

from discovery.config import Settings
from discovery.http import HttpClient, SourceUnavailable


class FakeResp:
    def __init__(self, status=200, data=None):
        self.status_code, self._data = status, data

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


def client(tmp_path, **kw):
    s = Settings(retries=1, backoff_s=0, cache_ttl_hours=1, **kw)
    return HttpClient(s, cache_dir=tmp_path)


def test_live_then_cache(tmp_path, monkeypatch):
    c = client(tmp_path)
    calls = []
    monkeypatch.setattr(c.session, "request", lambda *a, **k: calls.append(1) or FakeResp(200, {"x": 1}))
    assert c.request_json("S", "http://u") == {"x": 1}
    assert c.request_json("S", "http://u") == {"x": 1}
    assert len(calls) == 1
    assert [e.mode for e in c.provenance] == ["live", "cache"]


def test_stale_cache_used_when_source_down(tmp_path, monkeypatch):
    c = client(tmp_path)
    monkeypatch.setattr(c.session, "request", lambda *a, **k: FakeResp(200, {"x": 1}))
    c.request_json("S", "http://u")
    # age the cache beyond the TTL
    for f in tmp_path.glob("*.json"):
        w = json.loads(f.read_text())
        w["ts"] = time.time() - 10 * 3600
        f.write_text(json.dumps(w))

    def boom(*a, **k):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(c.session, "request", boom)
    assert c.request_json("S", "http://u") == {"x": 1}
    assert c.provenance[-1].mode == "stale-cache"


def test_unavailable_without_cache_raises(tmp_path, monkeypatch):
    c = client(tmp_path)
    monkeypatch.setattr(c.session, "request", lambda *a, **k: FakeResp(503))
    with pytest.raises(SourceUnavailable):
        c.request_json("S", "http://u")
    assert c.provenance[-1].mode == "failed"


def test_404_is_empty_answer(tmp_path, monkeypatch):
    c = client(tmp_path)
    monkeypatch.setattr(c.session, "request", lambda *a, **k: FakeResp(404))
    assert c.request_json("S", "http://u") is None


def test_offline_mode_never_calls_network(tmp_path, monkeypatch):
    c = client(tmp_path, offline=True)
    monkeypatch.setattr(c.session, "request", lambda *a, **k: pytest.fail("network used in offline mode"))
    with pytest.raises(SourceUnavailable):
        c.request_json("S", "http://u")
