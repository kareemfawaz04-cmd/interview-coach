"""Phase 5 tests: combined final report endpoints.

Whisper, audio decoding, MediaPipe landmark extraction, and every Claude API
call (Q&A, voice, body, final synthesis) are monkeypatched so the tests run
fast with no real media processing, model downloads, or API key. The
prerequisite analyses are created through the real Phase 2-4 endpoints so the
final-report gating checks run against genuinely stored rows.
"""

import importlib
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

FAKE_TRANSCRIPT = "Tell me about yourself. Well, um, I led the migration."

FAKE_QUESTIONS = [
    {
        "question": "Tell me about yourself.",
        "answer_summary": "Talked about the migration project.",
        "went_well": "Concrete example.",
        "weaknesses": "No structure.",
        "better_answer": "Present-past-future framing.",
        "improvement_tips": ["Prepare a 90-second intro."],
    }
]

FAKE_WORDS = [
    {"word": "Well,", "start": 0.0, "end": 0.3},
    {"word": "um,", "start": 0.4, "end": 0.6},
    {"word": "I", "start": 0.7, "end": 0.8},
    {"word": "led", "start": 0.9, "end": 1.1},
    {"word": "the", "start": 1.2, "end": 1.3},
    {"word": "migration.", "start": 1.4, "end": 2.0},
]

FAKE_VOICE_NARRATIVE = {
    "narrative": "Healthy pace, one filler.",
    "moments": [
        {"timestamp": "0:00", "kind": "hurt",
         "observation": "Opened with a filler.", "fix": "Pause silently instead."}
    ],
}

FAKE_FRAMES = [
    {
        "time": float(t),
        "face": {"smile": 0.05, "mouth_open": 0.05,
                 "mouth_width": 0.35, "brow_raise": 0.1},
        "hands": {"left": None, "right": [0.2 + 0.05 * t, 0.8]},
        "pose": {"nose": [0.5, 0.3], "left_shoulder": [0.65, 0.5],
                 "right_shoulder": [0.35, 0.5]},
    }
    for t in range(6)
]

FAKE_BODY_NARRATIVE = {
    "narrative": "Warm expression, natural gestures.",
    "moments": [
        {"timestamp": "0:03", "kind": "helped",
         "observation": "Smiling while gesturing.", "fix": "Keep it up."}
    ],
}

FAKE_REPORT = {
    "overall_score": 7,
    "overall_impression": "A solid performance with clear room to tighten "
    "answer structure and cut fillers.",
    "strengths": ["Concrete examples", "Warm, engaged body language",
                  "Healthy speaking pace"],
    "top_fixes": [
        {"fix": "Structure your answers", "why": "Answers rambled.",
         "how": "Practice STAR framing."},
        {"fix": "Cut opening fillers", "why": "First impression suffers.",
         "how": "Pause silently before answering."},
        {"fix": "Prepare an intro", "why": "'Tell me about yourself' was weak.",
         "how": "Rehearse a 90-second present-past-future intro."},
    ],
    "sections": {
        "qa": {"headline": "Good content, weak structure.",
               "review": "The migration example landed but lacked framing."},
        "voice": {"headline": "Confident pace, minor fillers.",
                  "review": "110 wpm with one filler at the open."},
        "body": {"headline": "Warm and engaged.",
                 "review": "Smiling with natural gesture activity."},
    },
}


@pytest.fixture()
def app_module(tmp_path, monkeypatch):
    """Fresh main module backed by throwaway storage, with every slow/paid
    step (whisper, audio decode, MediaPipe, all four Claude calls) stubbed."""
    monkeypatch.setenv("INTERVIEW_COACH_STORAGE", str(tmp_path / "storage"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    sys.modules.pop("main", None)
    main = importlib.import_module("main")
    monkeypatch.setattr(main, "transcribe_recording", lambda path: FAKE_TRANSCRIPT)
    monkeypatch.setattr(main, "analyze_transcript", lambda t: FAKE_QUESTIONS)
    monkeypatch.setattr(
        main, "transcribe_with_word_timestamps", lambda path: FAKE_WORDS
    )
    monkeypatch.setattr(
        main, "load_audio_samples",
        lambda path: np.full(2 * 16000, 0.2, dtype=np.float32),
    )
    monkeypatch.setattr(
        main, "analyze_voice_metrics", lambda metrics: FAKE_VOICE_NARRATIVE
    )
    monkeypatch.setattr(
        main, "extract_body_landmarks",
        lambda path, sample_fps=1.0: [dict(f) for f in FAKE_FRAMES],
    )
    monkeypatch.setattr(
        main, "analyze_body_metrics", lambda metrics: FAKE_BODY_NARRATIVE
    )
    monkeypatch.setattr(
        main, "synthesize_final_report", lambda qa, voice, body: dict(FAKE_REPORT)
    )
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


PREREQ_ENDPOINTS = {
    "qa": "analyze",
    "voice": "analyze-voice",
    "body": "analyze-body",
}


def run_prerequisites(client, session_id, which):
    """Run a subset of the three prerequisite analyses via the real endpoints."""
    for key in which:
        res = client.post(f"/api/sessions/{session_id}/{PREREQ_ENDPOINTS[key]}")
        assert res.status_code == 200, res.text


# --- Missing-prerequisite gating ----------------------------------------------

MISSING_LABELS = {
    "qa": "Q&A analysis",
    "voice": "voice & tone analysis",
    "body": "body language analysis",
}


@pytest.mark.parametrize(
    "present",
    [
        (),
        ("qa",),
        ("voice",),
        ("body",),
        ("qa", "voice"),
        ("qa", "body"),
        ("voice", "body"),
    ],
    ids=lambda p: "present=" + ("+".join(p) or "none"),
)
def test_final_report_requires_all_three_analyses(client, present):
    session_id = upload_session(client)
    run_prerequisites(client, session_id, present)

    res = client.post(f"/api/sessions/{session_id}/final-report")
    assert res.status_code == 409
    detail = res.json()["detail"]
    for key, label in MISSING_LABELS.items():
        if key in present:
            assert label not in detail
        else:
            assert label in detail

    # A rejected request must not auto-run anything or store a report.
    assert client.get(f"/api/sessions/{session_id}/final-report").status_code == 404
    for key in MISSING_LABELS:
        if key not in present:
            fetch = {"qa": "analysis", "voice": "voice-analysis",
                     "body": "body-analysis"}[key]
            assert client.get(f"/api/sessions/{session_id}/{fetch}").status_code == 404


def test_final_report_missing_session_returns_404(client):
    assert client.post("/api/sessions/nope/final-report").status_code == 404


# --- Successful synthesis ------------------------------------------------------


def test_generate_final_report_then_fetch(client):
    session_id = upload_session(client)
    run_prerequisites(client, session_id, ("qa", "voice", "body"))

    res = client.post(f"/api/sessions/{session_id}/final-report")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["session_id"] == session_id
    assert body["created_at"]
    assert body["report"] == FAKE_REPORT

    # Stored and retrievable afterwards.
    res = client.get(f"/api/sessions/{session_id}/final-report")
    assert res.status_code == 200
    stored = res.json()
    assert stored["session_id"] == session_id
    assert stored["report"] == FAKE_REPORT


def test_synthesis_receives_the_stored_analyses(client, app_module, monkeypatch):
    session_id = upload_session(client)
    run_prerequisites(client, session_id, ("qa", "voice", "body"))

    received = {}

    def capture(qa, voice, body):
        received.update(qa=qa, voice=voice, body=body)
        return dict(FAKE_REPORT)

    monkeypatch.setattr(app_module, "synthesize_final_report", capture)
    assert client.post(f"/api/sessions/{session_id}/final-report").status_code == 200

    assert received["qa"]["questions"] == FAKE_QUESTIONS
    assert received["voice"]["narrative"] == FAKE_VOICE_NARRATIVE["narrative"]
    assert received["voice"]["metrics"]["pace"]["total_words"] == len(FAKE_WORDS)
    assert received["body"]["narrative"] == FAKE_BODY_NARRATIVE["narrative"]
    assert received["body"]["metrics"]["frames_sampled"] == len(FAKE_FRAMES)


def test_regenerate_replaces_stored_report(client, app_module, monkeypatch):
    session_id = upload_session(client)
    run_prerequisites(client, session_id, ("qa", "voice", "body"))
    assert client.post(f"/api/sessions/{session_id}/final-report").status_code == 200

    updated = dict(FAKE_REPORT, overall_score=9,
                   overall_impression="Second take: much stronger.")
    monkeypatch.setattr(
        app_module, "synthesize_final_report", lambda qa, voice, body: updated
    )
    assert client.post(f"/api/sessions/{session_id}/final-report").status_code == 200

    stored = client.get(f"/api/sessions/{session_id}/final-report").json()
    assert stored["report"]["overall_score"] == 9
    assert stored["report"]["overall_impression"] == "Second take: much stronger."


# --- Error handling -------------------------------------------------------------


def test_final_report_without_api_key_returns_clear_500(client, monkeypatch):
    session_id = upload_session(client)
    run_prerequisites(client, session_id, ("qa", "voice", "body"))
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    res = client.post(f"/api/sessions/{session_id}/final-report")
    assert res.status_code == 500
    assert "ANTHROPIC_API_KEY" in res.json()["detail"]


def test_synthesis_failure_returns_500(client, app_module, monkeypatch):
    session_id = upload_session(client)
    run_prerequisites(client, session_id, ("qa", "voice", "body"))

    def boom(qa, voice, body):
        raise RuntimeError("api unreachable")

    monkeypatch.setattr(app_module, "synthesize_final_report", boom)
    res = client.post(f"/api/sessions/{session_id}/final-report")
    assert res.status_code == 500
    assert "Final report generation failed" in res.json()["detail"]


def test_fetch_final_report_missing_returns_404(client):
    session_id = upload_session(client)
    res = client.get(f"/api/sessions/{session_id}/final-report")
    assert res.status_code == 404
    assert "No final report" in res.json()["detail"]
