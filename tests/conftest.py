"""Shared test hygiene.

main.py loads the project's real .env (which may hold a working HF_TOKEN) at
import time. Tests must never see it: with a token present, the analyze
endpoint would attempt real pyannote diarization — a gated model download.
This autouse fixture points the loader at a nonexistent file and strips any
HF_TOKEN already in the environment, so diarization only runs where a test
explicitly sets a fake token and monkeypatches diarize_recording.
"""

import pytest


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch, tmp_path):
    monkeypatch.setenv("INTERVIEW_COACH_ENV_FILE", str(tmp_path / "no-such.env"))
    monkeypatch.delenv("HF_TOKEN", raising=False)
