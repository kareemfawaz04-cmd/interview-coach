"""Phase 2 tests: transcription + Q&A analysis endpoints.

Whisper transcription and the Claude API call are monkeypatched so the tests
run fast and need no real audio, model download, or API key.
"""

import importlib
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

FAKE_TRANSCRIPT = (
    "Tell me about a time you led a project. Well, at my last job I led the "
    "migration of our billing system and shipped it two weeks early."
)

FAKE_QUESTIONS = [
    {
        "question": "Tell me about a time you led a project.",
        "answer_summary": "Described leading a billing system migration.",
        "went_well": "Gave a concrete example with a measurable outcome.",
        "weaknesses": "Did not describe the team size or obstacles faced.",
        "better_answer": "Use the STAR structure: situation, task, action, result.",
        "improvement_tips": ["Quantify the impact.", "Mention how you handled setbacks."],
    }
]


@pytest.fixture()
def app_module(tmp_path, monkeypatch):
    """Fresh main module backed by throwaway storage, with stubbed
    transcription and Claude analysis."""
    monkeypatch.setenv("INTERVIEW_COACH_STORAGE", str(tmp_path / "storage"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    sys.modules.pop("main", None)
    main = importlib.import_module("main")
    monkeypatch.setattr(main, "transcribe_recording", lambda path: FAKE_TRANSCRIPT)
    monkeypatch.setattr(main, "analyze_transcript", lambda transcript: FAKE_QUESTIONS)
    return main


@pytest.fixture()
def client(app_module):
    with TestClient(app_module.app) as test_client:
        yield test_client


def upload_session(client) -> str:
    res = client.post(
        "/api/upload",
        files={"file": ("interview.webm", b"dummy video bytes", "video/webm")},
    )
    assert res.status_code == 201, res.text
    return res.json()["id"]


def test_analyze_then_fetch_analysis(client):
    session_id = upload_session(client)

    res = client.post(f"/api/sessions/{session_id}/analyze")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["session_id"] == session_id
    assert body["transcript"] == FAKE_TRANSCRIPT
    assert body["questions"] == FAKE_QUESTIONS
    assert body["created_at"]

    # Stored and retrievable afterwards.
    res = client.get(f"/api/sessions/{session_id}/analysis")
    assert res.status_code == 200
    stored = res.json()
    assert stored["transcript"] == FAKE_TRANSCRIPT
    assert stored["questions"] == FAKE_QUESTIONS


def test_reanalyze_replaces_stored_analysis(client, app_module, monkeypatch):
    session_id = upload_session(client)
    assert client.post(f"/api/sessions/{session_id}/analyze").status_code == 200

    updated = [dict(FAKE_QUESTIONS[0], went_well="Improved on second take.")]
    monkeypatch.setattr(app_module, "analyze_transcript", lambda transcript: updated)
    assert client.post(f"/api/sessions/{session_id}/analyze").status_code == 200

    stored = client.get(f"/api/sessions/{session_id}/analysis").json()
    assert stored["questions"] == updated


def test_analyze_missing_session_returns_404(client):
    assert client.post("/api/sessions/nope/analyze").status_code == 404


def test_analysis_missing_returns_404(client):
    session_id = upload_session(client)
    res = client.get(f"/api/sessions/{session_id}/analysis")
    assert res.status_code == 404
    assert "No analysis" in res.json()["detail"]


def test_analyze_without_api_key_returns_clear_500(client, monkeypatch):
    session_id = upload_session(client)
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    res = client.post(f"/api/sessions/{session_id}/analyze")
    assert res.status_code == 500
    assert "ANTHROPIC_API_KEY" in res.json()["detail"]


def test_transcription_failure_returns_500(client, app_module, monkeypatch):
    session_id = upload_session(client)

    def boom(path):
        raise RuntimeError("codec exploded")

    monkeypatch.setattr(app_module, "transcribe_recording", boom)
    res = client.post(f"/api/sessions/{session_id}/analyze")
    assert res.status_code == 500
    assert "Transcription failed" in res.json()["detail"]


def test_empty_transcript_returns_422(client, app_module, monkeypatch):
    session_id = upload_session(client)
    monkeypatch.setattr(app_module, "transcribe_recording", lambda path: "")
    res = client.post(f"/api/sessions/{session_id}/analyze")
    assert res.status_code == 422


def test_extract_json_tolerates_markdown_fences(app_module):
    fenced = '```json\n{"questions": []}\n```'
    assert app_module.extract_json(fenced) == {"questions": []}
    plain = 'Here you go: {"questions": [{"question": "hi"}]}'
    assert app_module.extract_json(plain) == {"questions": [{"question": "hi"}]}
    with pytest.raises(ValueError):
        app_module.extract_json("no json here")
