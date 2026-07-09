"""Speaker diarization tests: "who said what" merging, endpoints, fallback.

pyannote is never imported: diarize_recording is monkeypatched (or exercised
only up to its HF_TOKEN guard), Whisper transcription and the Claude call are
stubbed like in the other test files. No real HF token, model download, or
audio is needed.
"""

import importlib
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

FAKE_TRANSCRIPT = "Tell me about yourself. Sure, I am a backend engineer."

# Interviewer speaks 0–1.2 s, candidate 3.0–4.8 s.
FAKE_WORDS = [
    {"word": "Tell", "start": 0.0, "end": 0.3},
    {"word": "me", "start": 0.35, "end": 0.5},
    {"word": "about", "start": 0.55, "end": 0.8},
    {"word": "yourself.", "start": 0.85, "end": 1.2},
    {"word": "Sure,", "start": 3.0, "end": 3.3},
    {"word": "I", "start": 3.4, "end": 3.5},
    {"word": "am", "start": 3.55, "end": 3.7},
    {"word": "a", "start": 3.75, "end": 3.8},
    {"word": "backend", "start": 3.85, "end": 4.2},
    {"word": "engineer.", "start": 4.25, "end": 4.8},
]

# pyannote ids deliberately reversed: SPEAKER_01 talks first, so it must map
# to "Speaker 1" (labels follow first appearance, not pyannote's numbering).
FAKE_SEGMENTS = [
    {"speaker": "SPEAKER_01", "start": 0.0, "end": 1.5},
    {"speaker": "SPEAKER_00", "start": 2.9, "end": 5.0},
]

FAKE_QUESTIONS = [
    {
        "question": "Tell me about yourself.",
        "answer_summary": "Introduced themselves as a backend engineer.",
        "went_well": "Direct.",
        "weaknesses": "Too short.",
        "better_answer": "Add a highlight.",
        "improvement_tips": ["Prepare a 90-second intro."],
    }
]


@pytest.fixture()
def app_module(tmp_path, monkeypatch):
    """Fresh main module with fake HF token, stubbed transcription and Claude
    analysis, and a recorder capturing every analyze_transcript call."""
    monkeypatch.setenv("INTERVIEW_COACH_STORAGE", str(tmp_path / "storage"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    monkeypatch.setenv("HF_TOKEN", "hf-test-token-not-real")
    sys.modules.pop("main", None)
    main = importlib.import_module("main")
    monkeypatch.setattr(main, "transcribe_recording", lambda path: FAKE_TRANSCRIPT)
    monkeypatch.setattr(
        main, "transcribe_with_word_timestamps", lambda path: FAKE_WORDS
    )

    calls = []

    def fake_analyze(transcript, diarized=False):
        calls.append({"transcript": transcript, "diarized": diarized})
        return FAKE_QUESTIONS

    monkeypatch.setattr(main, "analyze_transcript", fake_analyze)
    main._test_analyze_calls = calls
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


def diarized_session(client, app_module, monkeypatch) -> str:
    """Upload + analyze with diarization stubbed to succeed."""
    monkeypatch.setattr(app_module, "diarize_recording", lambda path: FAKE_SEGMENTS)
    session_id = upload_session(client)
    res = client.post(f"/api/sessions/{session_id}/analyze")
    assert res.status_code == 200, res.text
    return session_id


# --- merging logic (pure functions) ------------------------------------------


def test_merge_words_with_speakers_groups_turns(app_module):
    turns = app_module.merge_words_with_speakers(FAKE_WORDS, FAKE_SEGMENTS)
    assert [t["speaker"] for t in turns] == ["Speaker 1", "Speaker 2"]
    assert turns[0]["text"] == "Tell me about yourself."
    assert turns[1]["text"] == "Sure, I am a backend engineer."
    assert (turns[0]["start"], turns[0]["end"]) == (0.0, 1.2)
    assert (turns[1]["start"], turns[1]["end"]) == (3.0, 4.8)


def test_merge_switches_turns_on_speaker_change(app_module):
    words = [
        {"word": "Hi.", "start": 0.0, "end": 0.4},
        {"word": "Hello.", "start": 2.0, "end": 2.4},
        {"word": "Ready?", "start": 4.0, "end": 4.4},
    ]
    segments = [
        {"speaker": "A", "start": 0.0, "end": 1.0},
        {"speaker": "B", "start": 1.8, "end": 2.6},
        {"speaker": "A", "start": 3.8, "end": 4.6},
    ]
    turns = app_module.merge_words_with_speakers(words, segments)
    assert [(t["speaker"], t["text"]) for t in turns] == [
        ("Speaker 1", "Hi."),
        ("Speaker 2", "Hello."),
        ("Speaker 1", "Ready?"),
    ]


def test_merge_assigns_out_of_segment_words_to_nearest(app_module):
    # Midpoint 1.9 falls in neither segment; Speaker 1's segment ends 0.4 s
    # away vs 1.0 s to Speaker 2's, so the word joins Speaker 1.
    words = [{"word": "Hello", "start": 1.8, "end": 2.0}]
    turns = app_module.merge_words_with_speakers(words, FAKE_SEGMENTS)
    assert [(t["speaker"], t["text"]) for t in turns] == [("Speaker 1", "Hello")]


def test_merge_empty_inputs(app_module):
    assert app_module.merge_words_with_speakers([], FAKE_SEGMENTS) == []
    assert app_module.merge_words_with_speakers(FAKE_WORDS, []) == []


def test_format_speaker_dialogue_and_custom_labels(app_module):
    turns = [
        {"speaker": "Speaker 1", "start": 0.0, "end": 1.2, "text": "Hi."},
        {"speaker": "Speaker 2", "start": 3.0, "end": 4.8, "text": "Hello."},
    ]
    assert (
        app_module.format_speaker_dialogue(turns)
        == "Speaker 1: Hi.\nSpeaker 2: Hello."
    )
    assert (
        app_module.format_speaker_dialogue(turns, {"Speaker 1": "John"})
        == "John: Hi.\nSpeaker 2: Hello."
    )
    assert app_module.default_speaker_labels(turns) == {
        "Speaker 1": "Speaker 1",
        "Speaker 2": "Speaker 2",
    }


def test_diarize_recording_without_token_raises_clear_error(app_module, monkeypatch):
    monkeypatch.delenv("HF_TOKEN")
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        app_module.diarize_recording(Path("whatever.wav"))


# --- analyze endpoint with diarization ---------------------------------------


def test_analyze_with_diarization_labels_dialogue(client, app_module, monkeypatch):
    session_id = diarized_session(client, app_module, monkeypatch)
    res = client.post(f"/api/sessions/{session_id}/analyze")
    body = res.json()
    assert body["transcript"] == FAKE_TRANSCRIPT
    assert body["questions"] == FAKE_QUESTIONS
    assert [t["speaker"] for t in body["speaker_turns"]] == ["Speaker 1", "Speaker 2"]
    assert body["speaker_labels"] == {
        "Speaker 1": "Speaker 1",
        "Speaker 2": "Speaker 2",
    }
    assert body["diarization_error"] is None
    # Claude received the speaker-labeled dialogue, not the flat transcript.
    call = app_module._test_analyze_calls[-1]
    assert call["diarized"] is True
    assert call["transcript"] == (
        "Speaker 1: Tell me about yourself.\n"
        "Speaker 2: Sure, I am a backend engineer."
    )


def test_analyze_falls_back_when_diarization_fails(client, app_module, monkeypatch):
    def boom(path):
        raise RuntimeError("GPU exploded")

    monkeypatch.setattr(app_module, "diarize_recording", boom)
    session_id = upload_session(client)
    res = client.post(f"/api/sessions/{session_id}/analyze")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["questions"] == FAKE_QUESTIONS
    assert body["speaker_turns"] is None
    assert "GPU exploded" in body["diarization_error"]
    # Flat-transcript behavior, exactly as before diarization existed.
    call = app_module._test_analyze_calls[-1]
    assert call["diarized"] is False
    assert call["transcript"] == FAKE_TRANSCRIPT


def test_analyze_falls_back_without_hf_token(client, app_module, monkeypatch):
    # Real diarize_recording stays in place: its HF_TOKEN guard trips before
    # pyannote would be imported, and the analysis still succeeds.
    monkeypatch.delenv("HF_TOKEN")
    session_id = upload_session(client)
    res = client.post(f"/api/sessions/{session_id}/analyze")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["questions"] == FAKE_QUESTIONS
    assert body["speaker_turns"] is None
    assert "HF_TOKEN" in body["diarization_error"]
    assert app_module._test_analyze_calls[-1]["diarized"] is False


# --- transcript endpoint ------------------------------------------------------


def test_transcript_endpoint_returns_speaker_turns(client, app_module, monkeypatch):
    session_id = diarized_session(client, app_module, monkeypatch)
    res = client.get(f"/api/sessions/{session_id}/transcript")
    assert res.status_code == 200
    body = res.json()
    assert body["diarized"] is True
    assert [t["speaker"] for t in body["turns"]] == ["Speaker 1", "Speaker 2"]
    assert body["turns"][0]["text"] == "Tell me about yourself."
    assert body["speaker_labels"] == {
        "Speaker 1": "Speaker 1",
        "Speaker 2": "Speaker 2",
    }


def test_transcript_endpoint_falls_back_to_flat(client, app_module, monkeypatch):
    def boom(path):
        raise RuntimeError("no diarization today")

    monkeypatch.setattr(app_module, "diarize_recording", boom)
    session_id = upload_session(client)
    assert client.post(f"/api/sessions/{session_id}/analyze").status_code == 200
    body = client.get(f"/api/sessions/{session_id}/transcript").json()
    assert body["diarized"] is False
    assert body["transcript"] == FAKE_TRANSCRIPT
    assert "turns" not in body


def test_transcript_missing_returns_404(client):
    assert client.get("/api/sessions/nope/transcript").status_code == 404
    session_id = upload_session(client)  # uploaded but never analyzed
    res = client.get(f"/api/sessions/{session_id}/transcript")
    assert res.status_code == 404
    assert "No transcript" in res.json()["detail"]


def test_reanalyze_without_diarization_clears_stored_turns(
    client, app_module, monkeypatch
):
    session_id = diarized_session(client, app_module, monkeypatch)
    assert client.get(f"/api/sessions/{session_id}/transcript").json()["diarized"]

    def boom(path):
        raise RuntimeError("token revoked")

    monkeypatch.setattr(app_module, "diarize_recording", boom)
    assert client.post(f"/api/sessions/{session_id}/analyze").status_code == 200
    body = client.get(f"/api/sessions/{session_id}/transcript").json()
    assert body["diarized"] is False
    assert body["transcript"] == FAKE_TRANSCRIPT


# --- speaker-labels endpoint ---------------------------------------------------


def test_speaker_labels_update_and_partial_merge(client, app_module, monkeypatch):
    session_id = diarized_session(client, app_module, monkeypatch)
    res = client.post(
        f"/api/sessions/{session_id}/speaker-labels",
        json={"Speaker 1": "Interviewer"},
    )
    assert res.status_code == 200, res.text
    assert res.json()["speaker_labels"] == {
        "Speaker 1": "Interviewer",
        "Speaker 2": "Speaker 2",
    }
    # Second partial update keeps the earlier rename.
    res = client.post(
        f"/api/sessions/{session_id}/speaker-labels", json={"Speaker 2": "Kareem"}
    )
    assert res.json()["speaker_labels"] == {
        "Speaker 1": "Interviewer",
        "Speaker 2": "Kareem",
    }
    # And the transcript endpoint reflects it, turns unchanged.
    body = client.get(f"/api/sessions/{session_id}/transcript").json()
    assert body["speaker_labels"] == {
        "Speaker 1": "Interviewer",
        "Speaker 2": "Kareem",
    }
    assert [t["speaker"] for t in body["turns"]] == ["Speaker 1", "Speaker 2"]


def test_speaker_labels_rejects_unknown_speaker(client, app_module, monkeypatch):
    session_id = diarized_session(client, app_module, monkeypatch)
    res = client.post(
        f"/api/sessions/{session_id}/speaker-labels", json={"Speaker 9": "Ghost"}
    )
    assert res.status_code == 400
    assert "Speaker 9" in res.json()["detail"]


def test_speaker_labels_rejects_empty_input(client, app_module, monkeypatch):
    session_id = diarized_session(client, app_module, monkeypatch)
    assert (
        client.post(f"/api/sessions/{session_id}/speaker-labels", json={}).status_code
        == 400
    )
    res = client.post(
        f"/api/sessions/{session_id}/speaker-labels", json={"Speaker 1": "   "}
    )
    assert res.status_code == 400
    assert "non-empty" in res.json()["detail"]


def test_speaker_labels_404_without_diarized_transcript(
    client, app_module, monkeypatch
):
    def boom(path):
        raise RuntimeError("nope")

    monkeypatch.setattr(app_module, "diarize_recording", boom)
    session_id = upload_session(client)
    assert client.post(f"/api/sessions/{session_id}/analyze").status_code == 200
    res = client.post(
        f"/api/sessions/{session_id}/speaker-labels", json={"Speaker 1": "John"}
    )
    assert res.status_code == 404
