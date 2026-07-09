"""Phase 1 smoke tests: app starts, disclaimer renders, upload → list → playback."""

import importlib
import sys

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """App instance backed by a throwaway storage directory."""
    monkeypatch.setenv("INTERVIEW_COACH_STORAGE", str(tmp_path / "storage"))
    sys.modules.pop("main", None)
    main = importlib.import_module("main")
    with TestClient(main.app) as test_client:
        yield test_client


def test_homepage_loads_with_disclaimer(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "recording calls or meetings without consent may be illegal" in res.text.lower()
    assert "solely responsible for obtaining consent" in res.text.lower()


def test_upload_then_appears_in_session_list(client):
    assert client.get("/api/sessions").json() == []

    res = client.post(
        "/api/upload",
        files={"file": ("mock interview.webm", b"dummy video bytes", "video/webm")},
    )
    assert res.status_code == 201, res.text
    session = res.json()
    assert session["original_filename"] == "mock interview.webm"
    assert session["file_type"] == "video/webm"

    sessions = client.get("/api/sessions").json()
    assert len(sessions) == 1
    assert sessions[0]["id"] == session["id"]
    assert sessions[0]["original_filename"] == "mock interview.webm"

    # Stored file streams back for playback.
    playback = client.get(f"/api/recordings/{session['id']}")
    assert playback.status_code == 200
    assert playback.content == b"dummy video bytes"


def test_rejects_unsupported_file_type(client):
    res = client.post(
        "/api/upload",
        files={"file": ("notes.txt", b"not a video", "text/plain")},
    )
    assert res.status_code == 400
    assert "Unsupported file type" in res.json()["detail"]


def test_rejects_empty_file(client):
    res = client.post(
        "/api/upload",
        files={"file": ("empty.mp4", b"", "video/mp4")},
    )
    assert res.status_code == 400


def test_missing_recording_returns_404(client):
    assert client.get("/api/recordings/does-not-exist").status_code == 404
