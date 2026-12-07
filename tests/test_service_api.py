import json

from cardioxai.api import create_app
from cardioxai.storage import StorageError


def test_assess_end_to_end(service, patient):
    r = service.assess(patient)
    assert 0 <= r["probability"] <= 1 and r["risk_level"] in {"low", "moderate", "high"}
    assert r["stored"] and service.repository.count() == 1
    assert set(r["timings_ms"]) >= {"validate_ms", "predict_ms", "explain_ms", "total_ms"}


def test_storage_failure_is_graceful(service, patient, monkeypatch):
    def broken(*a, **k):
        raise StorageError("disk full")
    monkeypatch.setattr(service.repository, "save", broken)
    r = service.assess(patient)
    assert r["stored"] is False and "storage_error" in r


def test_api_routes(service, patient):
    client = create_app(service).test_client()
    assert client.get("/api/v1/health").status_code == 200
    ok = client.post("/api/v1/assess", json=patient)
    assert ok.status_code == 200 and "explanation" in ok.get_json()
    fast = client.post("/api/v1/assess?explain=false", json=patient).get_json()
    assert fast["explanation"] is None
    bad = dict(patient, Age=300)
    r = client.post("/api/v1/assess", json=bad)
    assert r.status_code == 400 and "Age" in r.get_json()["fields"]
    assert client.post("/api/v1/assess", data="hello", content_type="text/plain").status_code == 415
    assert client.post("/api/v1/assess", data="{broken", content_type="application/json").status_code == 400
    assert client.get("/api/v1/nothing").status_code == 404
    assert client.post("/api/v1/assess", data=json.dumps({"x": "y" * 20000}),
                       content_type="application/json").status_code == 413
    m = client.get("/api/v1/metrics").get_json()
    assert m["requests"] >= 5 and m["server_errors"] == 0
    assert client.get("/api/v1/assessments?limit=5").get_json()["items"]
