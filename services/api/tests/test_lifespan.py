from fastapi.testclient import TestClient

from api.main import app


def test_lifespan_reconciliation_failure_is_nonfatal_with_diagnostic(
    monkeypatch, capsys
):
    def _failing_service():
        raise RuntimeError("serving service unavailable")

    monkeypatch.setattr(
        "orchestration.bootstrap.create_serving_service", _failing_service
    )

    with TestClient(app) as client:
        assert client.get("/").status_code == 200

    stderr = capsys.readouterr().err
    assert "startup deployment reconciliation skipped" in stderr
    assert "serving service unavailable" in stderr
