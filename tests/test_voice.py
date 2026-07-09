"""Phase 3 tests: voice & tone analysis endpoints.

Whisper word-timestamp transcription, audio decoding, and the Claude API call
are monkeypatched so the tests run fast with no real audio, model download, or
API key. The local signal processing (pace, pauses, fillers, energy) runs for
real on synthetic words/samples so the metric math itself is tested.
"""

import importlib
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

# 11 words over 6.0s (overall 110 wpm), one 2.0s pause at 2.0-4.0s, one "um"
# and one "you know" filler. Punctuation/case exercise word normalization.
FAKE_WORDS = [
    {"word": "Well,", "start": 0.0, "end": 0.3},
    {"word": "um,", "start": 0.4, "end": 0.6},
    {"word": "I", "start": 0.7, "end": 0.8},
    {"word": "led", "start": 0.9, "end": 1.1},
    {"word": "the", "start": 1.2, "end": 1.3},
    {"word": "migration", "start": 1.4, "end": 2.0},
    {"word": "you", "start": 4.0, "end": 4.2},
    {"word": "know,", "start": 4.3, "end": 4.5},
    {"word": "it", "start": 4.6, "end": 4.7},
    {"word": "shipped", "start": 4.8, "end": 5.2},
    {"word": "early.", "start": 5.3, "end": 6.0},
]

FAKE_NARRATIVE = {
    "narrative": "You spoke at a healthy pace but the long pause at 0:02 "
    "read as hesitation.",
    "moments": [
        {
            "timestamp": "0:02",
            "kind": "hurt",
            "observation": "A 2-second silence right after the question.",
            "fix": "Buy time out loud: 'Good question — let me think.'",
        }
    ],
}

SAMPLE_RATE = 16000


def fake_samples():
    """2s of quiet (amplitude 0.1) then 2s of loud (amplitude 0.5) audio."""
    quiet = np.full(2 * SAMPLE_RATE, 0.1, dtype=np.float32)
    loud = np.full(2 * SAMPLE_RATE, 0.5, dtype=np.float32)
    return np.concatenate([quiet, loud])


@pytest.fixture()
def app_module(tmp_path, monkeypatch):
    """Fresh main module backed by throwaway storage, with stubbed
    word-timestamp transcription, audio decoding, and Claude narrative."""
    monkeypatch.setenv("INTERVIEW_COACH_STORAGE", str(tmp_path / "storage"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    sys.modules.pop("main", None)
    main = importlib.import_module("main")
    monkeypatch.setattr(
        main, "transcribe_with_word_timestamps", lambda path: FAKE_WORDS
    )
    monkeypatch.setattr(main, "load_audio_samples", lambda path: fake_samples())
    monkeypatch.setattr(main, "analyze_voice_metrics", lambda metrics: FAKE_NARRATIVE)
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


# --- Endpoint behaviour ------------------------------------------------------


def test_analyze_voice_then_fetch(client):
    session_id = upload_session(client)

    res = client.post(f"/api/sessions/{session_id}/analyze-voice")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["session_id"] == session_id
    assert body["created_at"]
    assert body["narrative"] == FAKE_NARRATIVE["narrative"]
    assert body["moments"] == FAKE_NARRATIVE["moments"]

    metrics = body["metrics"]
    assert metrics["pace"]["overall_wpm"] == 110
    assert metrics["pace"]["total_words"] == 11
    assert metrics["pauses"]["count"] == 1
    assert metrics["pauses"]["items"][0] == {
        "start": 2.0, "end": 4.0, "duration_seconds": 2.0,
    }
    assert metrics["filler_words"]["total"] == 2
    assert metrics["filler_words"]["counts"] == {"um": 1, "you know": 1}
    assert metrics["energy"]["timeline"]

    # Stored and retrievable afterwards.
    res = client.get(f"/api/sessions/{session_id}/voice-analysis")
    assert res.status_code == 200
    stored = res.json()
    assert stored["metrics"] == metrics
    assert stored["narrative"] == FAKE_NARRATIVE["narrative"]
    assert stored["moments"] == FAKE_NARRATIVE["moments"]


def test_reanalyze_voice_replaces_stored(client, app_module, monkeypatch):
    session_id = upload_session(client)
    assert client.post(f"/api/sessions/{session_id}/analyze-voice").status_code == 200

    updated = dict(FAKE_NARRATIVE, narrative="Second take: much smoother.")
    monkeypatch.setattr(app_module, "analyze_voice_metrics", lambda metrics: updated)
    assert client.post(f"/api/sessions/{session_id}/analyze-voice").status_code == 200

    stored = client.get(f"/api/sessions/{session_id}/voice-analysis").json()
    assert stored["narrative"] == "Second take: much smoother."


def test_analyze_voice_missing_session_returns_404(client):
    assert client.post("/api/sessions/nope/analyze-voice").status_code == 404


def test_voice_analysis_missing_returns_404(client):
    session_id = upload_session(client)
    res = client.get(f"/api/sessions/{session_id}/voice-analysis")
    assert res.status_code == 404
    assert "No voice analysis" in res.json()["detail"]


def test_analyze_voice_without_api_key_returns_clear_500(client, monkeypatch):
    session_id = upload_session(client)
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    res = client.post(f"/api/sessions/{session_id}/analyze-voice")
    assert res.status_code == 500
    assert "ANTHROPIC_API_KEY" in res.json()["detail"]


def test_voice_transcription_failure_returns_500(client, app_module, monkeypatch):
    session_id = upload_session(client)

    def boom(path):
        raise RuntimeError("codec exploded")

    monkeypatch.setattr(app_module, "transcribe_with_word_timestamps", boom)
    res = client.post(f"/api/sessions/{session_id}/analyze-voice")
    assert res.status_code == 500
    assert "Transcription failed" in res.json()["detail"]


def test_no_words_returns_422(client, app_module, monkeypatch):
    session_id = upload_session(client)
    monkeypatch.setattr(app_module, "transcribe_with_word_timestamps", lambda path: [])
    res = client.post(f"/api/sessions/{session_id}/analyze-voice")
    assert res.status_code == 422


def test_audio_decode_failure_returns_500(client, app_module, monkeypatch):
    session_id = upload_session(client)

    def boom(path):
        raise RuntimeError("demuxer exploded")

    monkeypatch.setattr(app_module, "load_audio_samples", boom)
    res = client.post(f"/api/sessions/{session_id}/analyze-voice")
    assert res.status_code == 500
    assert "Audio decoding failed" in res.json()["detail"]


def test_narrative_failure_returns_500(client, app_module, monkeypatch):
    session_id = upload_session(client)

    def boom(metrics):
        raise RuntimeError("api unreachable")

    monkeypatch.setattr(app_module, "analyze_voice_metrics", boom)
    res = client.post(f"/api/sessions/{session_id}/analyze-voice")
    assert res.status_code == 500
    assert "Voice analysis failed" in res.json()["detail"]


# --- Local signal processing (real math on synthetic data) -------------------


def test_compute_voice_metrics(app_module):
    metrics = app_module.compute_voice_metrics(
        FAKE_WORDS, fake_samples(), SAMPLE_RATE, duration_seconds=6.0
    )

    pace = metrics["pace"]
    assert pace["overall_wpm"] == 110  # 11 words over 6.0s
    assert pace["speaking_span_seconds"] == 6.0
    # The 2s pause splits speech into two chunks: 6 words in 2s, 5 words in 2s.
    assert [(c["words"], c["wpm"]) for c in pace["chunks"]] == [(6, 180), (5, 150)]

    pauses = metrics["pauses"]
    assert pauses["threshold_seconds"] == 1.5
    assert pauses["count"] == 1
    assert pauses["total_seconds"] == 2.0
    assert pauses["items"] == [{"start": 2.0, "end": 4.0, "duration_seconds": 2.0}]

    fillers = metrics["filler_words"]
    assert fillers["total"] == 2
    assert fillers["per_minute"] == 20.0
    assert fillers["occurrences"] == [
        {"word": "um", "time": 0.4},
        {"word": "you know", "time": 4.0},
    ]

    energy = metrics["energy"]
    # 4s at 0.5s windows -> 8 points: four quiet (rms 0.1), four loud (rms 0.5).
    assert len(energy["timeline"]) == 8
    assert energy["rms_mean"] == pytest.approx(0.3, abs=1e-3)
    assert energy["quietest"]["rms"] == pytest.approx(0.1, abs=1e-3)
    assert energy["loudest"]["rms"] == pytest.approx(0.5, abs=1e-3)
    assert energy["loudest"]["time"] > energy["quietest"]["time"]
    assert energy["variation_coefficient"] == pytest.approx(0.667, abs=1e-2)


def test_filler_phrase_words_not_double_counted(app_module):
    # "sort of" must count once as a phrase, not also as stray single words,
    # while a following standalone "like" still counts.
    words = [
        {"word": "It", "start": 0.0, "end": 0.2},
        {"word": "was", "start": 0.3, "end": 0.5},
        {"word": "sort", "start": 0.6, "end": 0.8},
        {"word": "of", "start": 0.9, "end": 1.0},
        {"word": "like", "start": 1.1, "end": 1.3},
        {"word": "hard.", "start": 1.4, "end": 2.0},
    ]
    fillers = app_module.compute_filler_words(words)
    assert fillers["counts"] == {"sort of": 1, "like": 1}
    assert fillers["total"] == 2


def test_energy_timeline_is_bounded(app_module):
    # 5 minutes of audio -> 600 raw windows, downsampled to <= 120 points.
    long_audio = np.random.default_rng(0).normal(
        0, 0.2, 300 * SAMPLE_RATE
    ).astype(np.float32)
    energy = app_module.compute_energy(long_audio, SAMPLE_RATE)
    assert len(energy["timeline"]) <= 120
    assert energy["timeline"][-1]["time"] > 250  # still spans the recording
