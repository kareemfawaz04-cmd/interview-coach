"""Phase 4 tests: body language analysis endpoints.

MediaPipe landmark extraction and the Claude API call are monkeypatched so the
tests run fast with no real video decoding, no mediapipe import, no model
download, and no API key. The local aggregation math (expression labels,
gesture activity, posture, windowed timeline) runs for real on synthetic
per-frame landmark signals so the metric math itself is tested.
"""

import importlib
import sys

import pytest
from fastapi.testclient import TestClient


def make_frame(t, smile, hand_x):
    """One synthetic sampled frame: face + right hand + level shoulders."""
    return {
        "time": float(t),
        "face": {
            "smile": smile,
            "mouth_open": 0.05,
            "mouth_width": 0.35,
            "brow_raise": 0.1,
        },
        "hands": {"left": None, "right": [hand_x, 0.8]},
        # Person's left shoulder appears on the image's right side.
        "pose": {
            "nose": [0.5, 0.3],
            "left_shoulder": [0.65, 0.5],
            "right_shoulder": [0.35, 0.5],
        },
    }


# 12 frames sampled at 1 fps over 0-11s. Frames 0-4: neutral face (smile 0.0),
# right hand still at x=0.2. Frames 5-11: smiling (0.06), hand moving +0.1/s.
# Shoulders level and static throughout; nose fixed above the shoulder midpoint.
FAKE_FRAMES = [
    make_frame(t, smile=0.0 if t < 5 else 0.06,
               hand_x=0.2 if t < 5 else 0.2 + 0.1 * (t - 4))
    for t in range(12)
]

FAKE_NARRATIVE = {
    "narrative": "You started stiff but opened up: from 0:05 you smiled and "
    "gestured naturally, which reads as engaged.",
    "moments": [
        {
            "timestamp": "0:02",
            "kind": "hurt",
            "observation": "Hands completely still with a neutral expression.",
            "fix": "Use open palm gestures when making a key point.",
        },
        {
            "timestamp": "0:07",
            "kind": "helped",
            "observation": "Smiling while gesturing — reads as warm and engaged.",
            "fix": "Keep this energy from the very first answer.",
        },
    ],
}


@pytest.fixture()
def app_module(tmp_path, monkeypatch):
    """Fresh main module backed by throwaway storage, with stubbed MediaPipe
    landmark extraction and Claude narrative (mediapipe is never imported)."""
    monkeypatch.setenv("INTERVIEW_COACH_STORAGE", str(tmp_path / "storage"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    sys.modules.pop("main", None)
    main = importlib.import_module("main")
    monkeypatch.setattr(
        main, "extract_body_landmarks",
        lambda path, sample_fps=1.0: [dict(f) for f in FAKE_FRAMES],
    )
    monkeypatch.setattr(main, "analyze_body_metrics", lambda metrics: FAKE_NARRATIVE)
    return main


@pytest.fixture()
def client(app_module):
    with TestClient(app_module.app) as test_client:
        yield test_client


def upload_session(client, filename="interview.webm", content_type="video/webm") -> str:
    res = client.post(
        "/api/upload",
        files={"file": (filename, b"dummy media bytes", content_type)},
    )
    assert res.status_code == 201, res.text
    return res.json()["id"]


# --- Endpoint behaviour ------------------------------------------------------


def test_analyze_body_then_fetch(client):
    session_id = upload_session(client)

    res = client.post(f"/api/sessions/{session_id}/analyze-body")
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["session_id"] == session_id
    assert body["created_at"]
    assert body["narrative"] == FAKE_NARRATIVE["narrative"]
    assert body["moments"] == FAKE_NARRATIVE["moments"]

    metrics = body["metrics"]
    assert metrics["frames_sampled"] == 12
    assert metrics["detection"] == {
        "face_pct": 100.0, "pose_pct": 100.0, "any_hand_pct": 100.0,
    }
    assert metrics["expression"]["smiling_pct"] == pytest.approx(58.3, abs=0.1)
    assert metrics["timeline"]

    # Stored and retrievable afterwards.
    res = client.get(f"/api/sessions/{session_id}/body-analysis")
    assert res.status_code == 200
    stored = res.json()
    assert stored["metrics"] == metrics
    assert stored["narrative"] == FAKE_NARRATIVE["narrative"]
    assert stored["moments"] == FAKE_NARRATIVE["moments"]


def test_reanalyze_body_replaces_stored(client, app_module, monkeypatch):
    session_id = upload_session(client)
    assert client.post(f"/api/sessions/{session_id}/analyze-body").status_code == 200

    updated = dict(FAKE_NARRATIVE, narrative="Second take: much more animated.")
    monkeypatch.setattr(app_module, "analyze_body_metrics", lambda metrics: updated)
    assert client.post(f"/api/sessions/{session_id}/analyze-body").status_code == 200

    stored = client.get(f"/api/sessions/{session_id}/body-analysis").json()
    assert stored["narrative"] == "Second take: much more animated."


def test_analyze_body_missing_session_returns_404(client):
    assert client.post("/api/sessions/nope/analyze-body").status_code == 404


def test_body_analysis_missing_returns_404(client):
    session_id = upload_session(client)
    res = client.get(f"/api/sessions/{session_id}/body-analysis")
    assert res.status_code == 404
    assert "No body language analysis" in res.json()["detail"]


def test_analyze_body_audio_only_returns_422(client):
    session_id = upload_session(client, "answers.mp3", "audio/mpeg")
    res = client.post(f"/api/sessions/{session_id}/analyze-body")
    assert res.status_code == 422
    assert "audio-only" in res.json()["detail"]


def test_analyze_body_without_api_key_returns_clear_500(client, monkeypatch):
    session_id = upload_session(client)
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    res = client.post(f"/api/sessions/{session_id}/analyze-body")
    assert res.status_code == 500
    assert "ANTHROPIC_API_KEY" in res.json()["detail"]


def test_landmark_extraction_failure_returns_500(client, app_module, monkeypatch):
    session_id = upload_session(client)

    def boom(path, sample_fps=1.0):
        raise RuntimeError("decoder exploded")

    monkeypatch.setattr(app_module, "extract_body_landmarks", boom)
    res = client.post(f"/api/sessions/{session_id}/analyze-body")
    assert res.status_code == 500
    assert "Landmark extraction failed" in res.json()["detail"]


def test_no_person_detected_returns_422(client, app_module, monkeypatch):
    session_id = upload_session(client)
    empty_frames = [
        {"time": float(t), "face": None,
         "hands": {"left": None, "right": None}, "pose": None}
        for t in range(10)
    ]
    monkeypatch.setattr(
        app_module, "extract_body_landmarks",
        lambda path, sample_fps=1.0: empty_frames,
    )
    res = client.post(f"/api/sessions/{session_id}/analyze-body")
    assert res.status_code == 422
    assert "No person" in res.json()["detail"]


def test_body_narrative_failure_returns_500(client, app_module, monkeypatch):
    session_id = upload_session(client)

    def boom(metrics):
        raise RuntimeError("api unreachable")

    monkeypatch.setattr(app_module, "analyze_body_metrics", boom)
    res = client.post(f"/api/sessions/{session_id}/analyze-body")
    assert res.status_code == 500
    assert "Body language analysis failed" in res.json()["detail"]


# --- Local aggregation math (real math on synthetic frames) ------------------


def test_compute_body_metrics(app_module):
    metrics = app_module.compute_body_metrics(FAKE_FRAMES, duration_seconds=11.0)

    assert metrics["duration_seconds"] == 11.0
    assert metrics["frames_sampled"] == 12

    # 12 frames over 11s with 5s windows -> 3 windows: [0,5), [5,10), [10,11].
    timeline = metrics["timeline"]
    assert len(timeline) == 3
    assert [w["start"] for w in timeline] == [0.0, 5.0, 10.0]
    assert timeline[-1]["end"] == 11.0

    # Frames 0-4: neutral, hand still. Frames 5+: smiling, hand moving 0.1/s.
    assert timeline[0]["expression"] == "neutral"
    assert timeline[0]["smile_score"] == 0.0
    assert timeline[0]["gesture_activity"] == pytest.approx(0.0, abs=1e-9)
    assert timeline[1]["expression"] == "smiling"
    assert timeline[1]["smile_score"] == pytest.approx(0.06)
    assert timeline[1]["gesture_activity"] == pytest.approx(0.1, abs=1e-3)
    assert timeline[2]["expression"] == "smiling"

    expression = metrics["expression"]
    assert expression["smile_score_mean"] == pytest.approx(0.035, abs=1e-3)
    assert expression["smiling_pct"] == pytest.approx(58.3, abs=0.1)
    assert expression["frowning_pct"] == 0.0

    gesture = metrics["gesture"]
    # 11 frame pairs: 4 still (speed 0) + 7 moving at 0.1/s.
    assert gesture["activity_mean"] == pytest.approx(0.7 / 11, abs=1e-3)
    assert gesture["hands_visible_pct"] == 100.0
    assert gesture["most_active"]["speed"] == pytest.approx(0.1, abs=1e-3)

    posture = metrics["posture"]
    # Level, static shoulders; nose 0.2 above a 0.3-wide shoulder line.
    assert posture["shoulder_tilt_mean_deg"] == pytest.approx(0.0, abs=0.1)
    assert posture["head_drop_mean"] == pytest.approx(-0.6667, abs=1e-3)
    assert posture["sway_overall"] == pytest.approx(0.0, abs=1e-9)


def test_expression_labels(app_module):
    assert app_module._expression_label(None) == "no face"
    assert app_module._expression_label(0.05) == "smiling"
    assert app_module._expression_label(0.0) == "neutral"
    assert app_module._expression_label(-0.03) == "frowning"


def test_shoulder_tilt_folded_and_signed(app_module):
    # Level shoulders (mirrored image order) -> ~0°, not ~180°.
    level = app_module._posture_signals({
        "nose": [0.5, 0.3],
        "left_shoulder": [0.65, 0.5],
        "right_shoulder": [0.35, 0.5],
    })
    assert level["tilt_deg"] == pytest.approx(0.0, abs=1e-6)

    # One shoulder clearly higher -> a clearly nonzero tilt within (-90, 90].
    tilted = app_module._posture_signals({
        "nose": [0.5, 0.3],
        "left_shoulder": [0.65, 0.45],
        "right_shoulder": [0.35, 0.55],
    })
    assert abs(tilted["tilt_deg"]) == pytest.approx(18.43, abs=0.1)
    assert -90 < tilted["tilt_deg"] <= 90


def test_body_timeline_is_bounded(app_module):
    # ~17 minutes at 1 fps -> 1000 frames, windowed to <= 120 points.
    frames = [make_frame(t, smile=0.0, hand_x=0.5) for t in range(1000)]
    metrics = app_module.compute_body_metrics(frames, duration_seconds=999.0)
    timeline = metrics["timeline"]
    assert 1 <= len(timeline) <= 120
    assert timeline[-1]["end"] >= 990  # still spans the recording


def test_missing_landmarks_dont_break_aggregation(app_module):
    # Face visible but pose/hands lost for part of the video: aggregation must
    # skip the gaps rather than crash, and detection percentages reflect them.
    frames = [make_frame(t, smile=0.06, hand_x=0.5) for t in range(12)]
    for f in frames[6:]:
        f["pose"] = None
        f["hands"] = {"left": None, "right": None}
        f["face"] = None
    metrics = app_module.compute_body_metrics(frames, duration_seconds=11.0)
    assert metrics["detection"]["face_pct"] == 50.0
    assert metrics["detection"]["pose_pct"] == 50.0
    assert metrics["detection"]["any_hand_pct"] == 50.0
    assert metrics["expression"]["smiling_pct"] == 100.0
    last_window = metrics["timeline"][-1]
    assert last_window["expression"] == "no face"
    assert last_window["shoulder_tilt_deg"] is None
