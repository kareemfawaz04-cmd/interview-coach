"""interview-coach — Phases 1–5: upload/record/playback + Q&A analysis
+ voice & tone analysis + body language analysis + combined final report,
plus optional speaker diarization ("who said what").

Local-only, single-user FastAPI app. Recordings are stored on disk under
storage/recordings/ and metadata is kept in a local SQLite database.
Transcription, voice signal processing (pace, pauses, filler words,
energy), body-landmark extraction (MediaPipe: face, hands, pose), and
speaker diarization (pyannote.audio, requires HF_TOKEN) all run locally;
the Q&A review, voice-narrative, body-language-narrative, and
final-report synthesis steps use the Anthropic Claude API (requires
ANTHROPIC_API_KEY) — text/metrics/landmark-summaries only, never audio,
video, or image frames.
"""

import json
import math
import os
import re
import sqlite3
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

BASE_DIR = Path(__file__).resolve().parent


def _load_env_file(path: Path) -> None:
    """Minimal .env loader (KEY=VALUE lines, # comments). Values already in
    the environment win, so `export HF_TOKEN=...` still works — the same
    plain-os.environ convention used for ANTHROPIC_API_KEY everywhere else.
    """
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if key:
            os.environ.setdefault(key, value)


_load_env_file(Path(os.environ.get("INTERVIEW_COACH_ENV_FILE", BASE_DIR / ".env")))

STORAGE_DIR = Path(os.environ.get("INTERVIEW_COACH_STORAGE", BASE_DIR / "storage"))
RECORDINGS_DIR = STORAGE_DIR / "recordings"
DB_PATH = STORAGE_DIR / "sessions.db"
STATIC_DIR = BASE_DIR / "static"

MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB
CHUNK_SIZE = 1024 * 1024  # 1 MB

ALLOWED_EXTENSIONS = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".m4a": "audio/mp4",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
}

app = FastAPI(title="interview-coach", version="0.1.0")


def init_storage() -> None:
    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                original_filename TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                uploaded_at TEXT NOT NULL,
                file_type TEXT NOT NULL,
                duration_seconds REAL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                session_id TEXT PRIMARY KEY
                    REFERENCES sessions(id) ON DELETE CASCADE,
                created_at TEXT NOT NULL,
                transcript TEXT NOT NULL,
                questions_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS voice_analyses (
                session_id TEXT PRIMARY KEY
                    REFERENCES sessions(id) ON DELETE CASCADE,
                created_at TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                narrative_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS body_analyses (
                session_id TEXT PRIMARY KEY
                    REFERENCES sessions(id) ON DELETE CASCADE,
                created_at TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                narrative_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS final_reports (
                session_id TEXT PRIMARY KEY
                    REFERENCES sessions(id) ON DELETE CASCADE,
                created_at TEXT NOT NULL,
                report_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS transcripts (
                session_id TEXT PRIMARY KEY
                    REFERENCES sessions(id) ON DELETE CASCADE,
                created_at TEXT NOT NULL,
                turns_json TEXT NOT NULL,
                speaker_labels_json TEXT NOT NULL
            )
            """
        )


init_storage()


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def probe_duration(path: Path) -> float | None:
    """Best-effort media duration in seconds via ffprobe; None if unavailable."""
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-show_entries", "format=duration",
                "-of", "csv=p=0",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0 and result.stdout.strip():
            return round(float(result.stdout.strip()), 2)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def sanitize_filename(name: str) -> str:
    name = Path(name).name  # strip any directory components
    name = re.sub(r"[^\w.\- ]", "_", name).strip() or "recording"
    return name[:200]


def row_to_dict(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "original_filename": row["original_filename"],
        "uploaded_at": row["uploaded_at"],
        "file_type": row["file_type"],
        "duration_seconds": row["duration_seconds"],
    }


@app.get("/")
def homepage() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")


@app.get("/api/sessions")
def list_sessions() -> list[dict]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM sessions ORDER BY uploaded_at DESC"
        ).fetchall()
    return [row_to_dict(r) for r in rows]


@app.post("/api/upload")
async def upload(request: Request, file: UploadFile) -> JSONResponse:
    original_name = sanitize_filename(file.filename or "recording")
    ext = Path(original_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext or 'unknown'}'. "
            f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )

    # Fast reject when the client declares an oversized body up front.
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (limit is 2 GB).")

    session_id = uuid.uuid4().hex
    stored_path = RECORDINGS_DIR / f"{session_id}{ext}"

    total = 0
    try:
        with open(stored_path, "wb") as out:
            while chunk := await file.read(CHUNK_SIZE):
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413, detail="File too large (limit is 2 GB)."
                    )
                out.write(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    except Exception:
        stored_path.unlink(missing_ok=True)
        raise

    record = {
        "id": session_id,
        "original_filename": original_name,
        "stored_path": str(stored_path),
        "uploaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "file_type": ALLOWED_EXTENSIONS[ext],
        "duration_seconds": probe_duration(stored_path),
    }
    with get_db() as conn:
        conn.execute(
            "INSERT INTO sessions VALUES (:id, :original_filename, :stored_path,"
            " :uploaded_at, :file_type, :duration_seconds)",
            record,
        )

    del record["stored_path"]
    return JSONResponse(record, status_code=201)


@app.get("/api/recordings/{session_id}")
def get_recording(session_id: str) -> FileResponse:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
    if row is None or not Path(row["stored_path"]).is_file():
        raise HTTPException(status_code=404, detail="Recording not found.")
    return FileResponse(row["stored_path"], media_type=row["file_type"])


# --- Phase 2: transcription + Q&A analysis ---------------------------------

WHISPER_MODEL_SIZE = os.environ.get("INTERVIEW_COACH_WHISPER_MODEL", "base")
CLAUDE_MODEL = os.environ.get("INTERVIEW_COACH_CLAUDE_MODEL", "claude-sonnet-5")

_whisper_model = None

ANALYSIS_SYSTEM_PROMPT = """\
You are an experienced interview coach reviewing the transcript of a recorded
interview. The transcript has no speaker labels; infer from context which
parts are the interviewer's questions and which are the candidate's answers.

Respond with ONLY a JSON object (no markdown fences, no commentary) with this
exact shape:
{
  "questions": [
    {
      "question": "what the interviewer asked, paraphrased or quoted",
      "answer_summary": "brief summary of how the candidate answered",
      "went_well": "what the candidate did well in this answer",
      "weaknesses": "what was weak, wrong, or missing in this answer",
      "better_answer": "what a strong answer would have said instead",
      "improvement_tips": ["concrete, actionable tip", "..."]
    }
  ]
}

Cover every interviewer question you can identify, in order. If the
transcript contains no identifiable interview questions, return
{"questions": []}."""

DIARIZED_ANALYSIS_SYSTEM_PROMPT = """\
You are an experienced interview coach reviewing the transcript of a recorded
interview. The transcript is labeled by speaker ("Speaker 1:", "Speaker 2:",
...). Work out from the dialogue which speaker is the interviewer asking the
questions and which is the candidate answering them — the numbering is
arbitrary (either may talk first), so attribute each question and answer to
the right speaker even across multiple back-and-forth exchanges.

Respond with ONLY a JSON object (no markdown fences, no commentary) with this
exact shape:
{
  "questions": [
    {
      "question": "what the interviewer asked, paraphrased or quoted",
      "answer_summary": "brief summary of how the candidate answered",
      "went_well": "what the candidate did well in this answer",
      "weaknesses": "what was weak, wrong, or missing in this answer",
      "better_answer": "what a strong answer would have said instead",
      "improvement_tips": ["concrete, actionable tip", "..."]
    }
  ]
}

Cover every interviewer question you can identify, in order. If the
transcript contains no identifiable interview questions, return
{"questions": []}."""


def _get_whisper_model():
    """Lazily load and cache the faster-whisper model for the process."""
    global _whisper_model
    from faster_whisper import WhisperModel

    if _whisper_model is None:
        _whisper_model = WhisperModel(
            WHISPER_MODEL_SIZE, device="cpu", compute_type="int8"
        )
    return _whisper_model


def transcribe_recording(path: Path) -> str:
    """Transcribe a stored recording locally with faster-whisper.

    The model is loaded lazily on first use and cached for the process
    lifetime. Tests monkeypatch this function to avoid the model download.
    """
    segments, _info = _get_whisper_model().transcribe(str(path))
    return " ".join(seg.text.strip() for seg in segments).strip()


def extract_json(text: str) -> dict:
    """Parse a JSON object out of an LLM reply, tolerating markdown fences."""
    text = text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("No JSON object found in model reply.")
    return json.loads(text[start : end + 1])


def analyze_transcript(transcript: str, diarized: bool = False) -> list[dict]:
    """Send the transcript to the Claude API; return the per-question review.

    When diarized, `transcript` is speaker-labeled dialogue ("Speaker 1: ...")
    and the prompt asks Claude to attribute questions/answers by speaker
    instead of inferring speakers from context.
    Tests monkeypatch this function to avoid real API calls.
    """
    import anthropic

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=8000,
        system=DIARIZED_ANALYSIS_SYSTEM_PROMPT if diarized else ANALYSIS_SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": (
                    "Here is the speaker-labeled interview transcript:"
                    if diarized
                    else "Here is the interview transcript:"
                )
                + f"\n\n{transcript}",
            }
        ],
    )
    reply = "".join(
        block.text for block in response.content if block.type == "text"
    )
    parsed = extract_json(reply)
    questions = parsed.get("questions")
    if not isinstance(questions, list):
        raise ValueError("Model reply did not contain a 'questions' list.")
    return questions


def analysis_to_dict(row: sqlite3.Row) -> dict:
    return {
        "session_id": row["session_id"],
        "created_at": row["created_at"],
        "transcript": row["transcript"],
        "questions": json.loads(row["questions_json"]),
    }


@app.post("/api/sessions/{session_id}/analyze")
def analyze_session(session_id: str) -> dict:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
    if row is None or not Path(row["stored_path"]).is_file():
        raise HTTPException(status_code=404, detail="Recording not found.")

    # Fail fast before spending minutes on transcription.
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise HTTPException(
            status_code=500,
            detail="ANTHROPIC_API_KEY is not set. The Q&A analysis step uses "
            "the Anthropic Claude API — export ANTHROPIC_API_KEY and restart "
            "the server to enable analysis.",
        )

    path = Path(row["stored_path"])
    try:
        transcript = transcribe_recording(path)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Transcription failed: {exc}"
        ) from exc
    if not transcript:
        raise HTTPException(
            status_code=422,
            detail="No speech could be transcribed from this recording.",
        )

    # Speaker diarization is an enhancement, never a requirement: any failure
    # (missing HF_TOKEN, missing pyannote, model or audio errors) falls back
    # to the flat-transcript analysis exactly as before.
    speaker_turns = None
    diarization_error = None
    try:
        segments = diarize_recording(path)
        words = transcribe_with_word_timestamps(path)
        speaker_turns = merge_words_with_speakers(words, segments) or None
        if speaker_turns is None:
            diarization_error = "Diarization produced no usable speaker segments."
    except Exception as exc:
        diarization_error = f"Speaker diarization unavailable: {exc}"

    speaker_labels = default_speaker_labels(speaker_turns) if speaker_turns else None

    try:
        if speaker_turns:
            questions = analyze_transcript(
                format_speaker_dialogue(speaker_turns), diarized=True
            )
        else:
            questions = analyze_transcript(transcript)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Analysis failed: {exc}"
        ) from exc

    record = {
        "session_id": session_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "transcript": transcript,
        "questions_json": json.dumps(questions),
    }
    with get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO analyses VALUES "
            "(:session_id, :created_at, :transcript, :questions_json)",
            record,
        )
        if speaker_turns:
            conn.execute(
                "INSERT OR REPLACE INTO transcripts VALUES (?, ?, ?, ?)",
                (
                    session_id,
                    record["created_at"],
                    json.dumps(speaker_turns),
                    json.dumps(speaker_labels),
                ),
            )
        else:
            # Don't leave a stale speaker-labeled transcript from an earlier
            # run alongside a newer flat analysis.
            conn.execute(
                "DELETE FROM transcripts WHERE session_id = ?", (session_id,)
            )

    return {
        "session_id": session_id,
        "created_at": record["created_at"],
        "transcript": transcript,
        "questions": questions,
        "speaker_turns": speaker_turns,
        "speaker_labels": speaker_labels,
        "diarization_error": diarization_error,
    }


@app.get("/api/sessions/{session_id}/analysis")
def get_analysis(session_id: str) -> dict:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM analyses WHERE session_id = ?", (session_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(
            status_code=404, detail="No analysis found for this session."
        )
    return analysis_to_dict(row)


# --- Speaker diarization ("who said what") -----------------------------------
#
# Optional enhancement over the Phase 2 analysis. pyannote.audio's gated
# speaker-diarization-3.1 pipeline (needs an HF_TOKEN with access to the
# model, e.g. via a .env file) runs locally over the recording's audio and
# labels who spoke when. Those segments are merged with the Whisper word
# timestamps into speaker turns that (a) feed the Q&A analysis as labeled
# dialogue and (b) are stored in the `transcripts` table for the "who said
# what" view. Diarization failing — for any reason — just means the analysis
# falls back to the flat transcript exactly as before.

DIARIZATION_MODEL = "pyannote/speaker-diarization-3.1"

_diarization_pipeline = None


def _get_diarization_pipeline():
    """Lazily load and cache the pyannote pipeline for the process."""
    global _diarization_pipeline
    if _diarization_pipeline is None:
        from pyannote.audio import Pipeline

        pipeline = Pipeline.from_pretrained(
            DIARIZATION_MODEL, use_auth_token=os.environ["HF_TOKEN"]
        )
        if pipeline is None:
            raise RuntimeError(
                f"could not load {DIARIZATION_MODEL} — check that your "
                "HF_TOKEN has been granted access to the gated model."
            )
        _diarization_pipeline = pipeline
    return _diarization_pipeline


def diarize_recording(path: Path) -> list[dict]:
    """Run speaker diarization locally over the recording's audio.

    Returns [{"speaker": "SPEAKER_00", "start": float, "end": float}, ...]
    sorted by start time. The audio is decoded with the same PyAV path as
    Phase 3, so every allowed upload format (including video) works. Tests
    monkeypatch this function to avoid the gated model download.
    """
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError(
            "HF_TOKEN is not set. Speaker diarization uses the gated "
            f"{DIARIZATION_MODEL} Hugging Face model — put HF_TOKEN=... in "
            "the project's .env file (or export it) and restart the server."
        )
    import numpy as np
    import torch

    samples = np.asarray(load_audio_samples(path), dtype=np.float32).reshape(1, -1)
    annotation = _get_diarization_pipeline()(
        {"waveform": torch.from_numpy(samples), "sample_rate": AUDIO_SAMPLE_RATE}
    )
    segments = [
        {"speaker": label, "start": round(turn.start, 3), "end": round(turn.end, 3)}
        for turn, _track, label in annotation.itertracks(yield_label=True)
    ]
    segments.sort(key=lambda s: (s["start"], s["end"]))
    return segments


def merge_words_with_speakers(words: list[dict], segments: list[dict]) -> list[dict]:
    """Merge Whisper word timestamps with diarization segments into turns.

    Each word goes to the segment containing its midpoint (or the nearest
    segment — Whisper and pyannote timestamps never align exactly), and
    consecutive words from the same speaker become one turn:
    [{"speaker", "start", "end", "text"}, ...]. Pyannote's arbitrary
    SPEAKER_xx ids become "Speaker 1", "Speaker 2", ... in order of first
    appearance.
    """
    if not words or not segments:
        return []
    segments = sorted(segments, key=lambda s: (s["start"], s["end"]))
    labels: dict[str, str] = {}
    for seg in segments:
        labels.setdefault(seg["speaker"], f"Speaker {len(labels) + 1}")

    def nearest_speaker(mid: float) -> str:
        best, best_gap = segments[0], math.inf
        for seg in segments:
            if seg["start"] <= mid <= seg["end"]:
                return seg["speaker"]
            gap = min(abs(mid - seg["start"]), abs(mid - seg["end"]))
            if gap < best_gap:
                best, best_gap = seg, gap
        return best["speaker"]

    turns: list[dict] = []
    for word in words:
        text = word["word"].strip()
        if not text:
            continue
        speaker = labels[nearest_speaker((word["start"] + word["end"]) / 2)]
        if turns and turns[-1]["speaker"] == speaker:
            turns[-1]["end"] = word["end"]
            turns[-1]["text"] += " " + text
        else:
            turns.append(
                {
                    "speaker": speaker,
                    "start": word["start"],
                    "end": word["end"],
                    "text": text,
                }
            )
    return turns


def default_speaker_labels(turns: list[dict]) -> dict[str, str]:
    """Identity mapping ({"Speaker 1": "Speaker 1", ...}) that the
    speaker-labels endpoint (and a future rename UI) can overwrite with real
    names without touching the stored turns."""
    labels: dict[str, str] = {}
    for turn in turns:
        labels.setdefault(turn["speaker"], turn["speaker"])
    return labels


def format_speaker_dialogue(
    turns: list[dict], labels: dict[str, str] | None = None
) -> str:
    """Render speaker turns as "Speaker 1: ..." dialogue lines."""
    labels = labels or {}
    return "\n".join(
        f"{labels.get(t['speaker'], t['speaker'])}: {t['text']}" for t in turns
    )


def transcript_to_dict(row: sqlite3.Row) -> dict:
    return {
        "session_id": row["session_id"],
        "created_at": row["created_at"],
        "diarized": True,
        "turns": json.loads(row["turns_json"]),
        "speaker_labels": json.loads(row["speaker_labels_json"]),
    }


@app.get("/api/sessions/{session_id}/transcript")
def get_transcript(session_id: str) -> dict:
    """Speaker-labeled turns when diarization ran; the flat transcript
    otherwise."""
    with get_db() as conn:
        trow = conn.execute(
            "SELECT * FROM transcripts WHERE session_id = ?", (session_id,)
        ).fetchone()
        arow = conn.execute(
            "SELECT * FROM analyses WHERE session_id = ?", (session_id,)
        ).fetchone()
    if trow is not None:
        return transcript_to_dict(trow)
    if arow is not None:
        return {
            "session_id": session_id,
            "created_at": arow["created_at"],
            "diarized": False,
            "transcript": arow["transcript"],
        }
    raise HTTPException(
        status_code=404,
        detail="No transcript found for this session. Run the Q&A analysis first.",
    )


@app.post("/api/sessions/{session_id}/speaker-labels")
def update_speaker_labels(session_id: str, labels: dict[str, str]) -> dict:
    """Rename speakers, e.g. {"Speaker 1": "Interviewer", "Speaker 2": "Me"}.

    Partial updates are fine — unmentioned speakers keep their current name.
    The stored turns keep the canonical "Speaker N" keys; only the display
    mapping changes.
    """
    if not labels:
        raise HTTPException(
            status_code=400,
            detail='Provide at least one label, e.g. {"Speaker 1": "Interviewer"}.',
        )
    with get_db() as conn:
        trow = conn.execute(
            "SELECT * FROM transcripts WHERE session_id = ?", (session_id,)
        ).fetchone()
        if trow is None:
            raise HTTPException(
                status_code=404,
                detail="No speaker-labeled transcript for this session — run "
                "the Q&A analysis (with diarization available) first.",
            )
        stored = json.loads(trow["speaker_labels_json"])
        unknown = sorted(set(labels) - set(stored))
        if unknown:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown speaker(s): {', '.join(unknown)}. "
                f"Known: {', '.join(stored)}.",
            )
        cleaned = {key: value.strip() for key, value in labels.items()}
        if not all(cleaned.values()):
            raise HTTPException(
                status_code=400, detail="Speaker names must be non-empty."
            )
        stored.update(cleaned)
        conn.execute(
            "UPDATE transcripts SET speaker_labels_json = ? WHERE session_id = ?",
            (json.dumps(stored), session_id),
        )
    return {"session_id": session_id, "speaker_labels": stored}


# --- Phase 3: voice & tone analysis -----------------------------------------
#
# All signal processing is local and free: word timestamps come from the same
# faster-whisper model, audio samples are decoded with faster-whisper's
# bundled PyAV decoder (no system ffmpeg, no extra audio libraries), and the
# metrics are plain numpy math. Only the final interpretive narrative goes to
# the Claude API — as computed numbers, never audio.

AUDIO_SAMPLE_RATE = 16000
PAUSE_THRESHOLD_SECONDS = 1.5
ENERGY_WINDOW_SECONDS = 0.5
MAX_ENERGY_POINTS = 120

FILLER_WORDS = {
    "um", "uh", "umm", "uhh", "uhm", "erm", "er", "hmm", "mhm",
    "like", "basically", "literally", "actually",
}
FILLER_PHRASES = [("you", "know"), ("sort", "of"), ("kind", "of"), ("i", "mean")]

VOICE_SYSTEM_PROMPT = """\
You are an experienced interview coach. You are given objective voice-delivery
metrics computed from a candidate's recorded interview: speaking pace in words
per minute (overall and per pause-delimited stretch of speech), long pauses
(start/end/duration), filler-word counts with timestamps, and an RMS loudness
timeline showing energy/volume variation. All timestamps are seconds from the
start of the recording.

Respond with ONLY a JSON object (no markdown fences, no commentary) with this
exact shape:
{
  "narrative": "a few paragraphs, written directly to the candidate, interpreting what the pace, pauses, filler words, and energy patterns likely conveyed to an interviewer (confidence, hesitation, nervousness, flatness, enthusiasm), and how to improve",
  "moments": [
    {
      "timestamp": "M:SS",
      "kind": "helped" or "hurt",
      "observation": "what happened in the delivery at this moment and how it likely read to the interviewer",
      "fix": "one concrete, actionable way to keep or fix it"
    }
  ]
}

Ground every claim in the numbers provided and cite specific moments. Include
the most notable helped/hurt moments (roughly 3-8), in chronological order."""


def transcribe_with_word_timestamps(path: Path) -> list[dict]:
    """Transcribe locally with per-word timestamps.

    Returns [{"word": str, "start": float, "end": float}, ...] in order.
    Tests monkeypatch this function to avoid the model download.
    """
    segments, _info = _get_whisper_model().transcribe(
        str(path), word_timestamps=True
    )
    words = []
    for seg in segments:
        for w in seg.words or []:
            words.append(
                {
                    "word": w.word.strip(),
                    "start": round(w.start, 3),
                    "end": round(w.end, 3),
                }
            )
    return words


def load_audio_samples(path: Path):
    """Decode a recording to mono float32 samples at 16 kHz (numpy array).

    Uses faster-whisper's bundled PyAV decoder so every allowed upload format
    works without system ffmpeg. Tests monkeypatch this function.
    """
    from faster_whisper.audio import decode_audio

    return decode_audio(str(path), sampling_rate=AUDIO_SAMPLE_RATE)


def _normalize_word(word: str) -> str:
    return re.sub(r"[^\w']", "", word).lower()


def compute_pace_and_pauses(words: list[dict]) -> tuple[dict, dict]:
    """Words-per-minute (overall + per pause-delimited chunk) and long pauses."""
    span = words[-1]["end"] - words[0]["start"]
    pauses = []
    chunks = []
    chunk_start = 0
    for i in range(1, len(words)):
        gap = words[i]["start"] - words[i - 1]["end"]
        if gap > PAUSE_THRESHOLD_SECONDS:
            pauses.append(
                {
                    "start": words[i - 1]["end"],
                    "end": words[i]["start"],
                    "duration_seconds": round(gap, 2),
                }
            )
            chunks.append(words[chunk_start:i])
            chunk_start = i
    chunks.append(words[chunk_start:])

    chunk_dicts = []
    for chunk in chunks:
        chunk_span = chunk[-1]["end"] - chunk[0]["start"]
        chunk_dicts.append(
            {
                "start": chunk[0]["start"],
                "end": chunk[-1]["end"],
                "words": len(chunk),
                # WPM over a sub-second chunk is meaningless noise.
                "wpm": round(len(chunk) / chunk_span * 60)
                if chunk_span >= 1.0
                else None,
            }
        )

    pace = {
        "total_words": len(words),
        "speaking_span_seconds": round(span, 2),
        "overall_wpm": round(len(words) / span * 60) if span > 0 else None,
        "chunks": chunk_dicts,
    }
    pause_info = {
        "threshold_seconds": PAUSE_THRESHOLD_SECONDS,
        "count": len(pauses),
        "total_seconds": round(sum(p["duration_seconds"] for p in pauses), 2),
        "items": pauses,
    }
    return pace, pause_info


def compute_filler_words(words: list[dict]) -> dict:
    """Count filler words/phrases via keyword matching, with timestamps."""
    normalized = [_normalize_word(w["word"]) for w in words]
    counts: dict[str, int] = {}
    occurrences = []
    used = [False] * len(words)  # a word consumed by a phrase isn't recounted

    for i in range(len(words) - 1):
        for phrase in FILLER_PHRASES:
            if (normalized[i], normalized[i + 1]) == phrase and not used[i]:
                label = " ".join(phrase)
                counts[label] = counts.get(label, 0) + 1
                occurrences.append({"word": label, "time": words[i]["start"]})
                used[i] = used[i + 1] = True

    for i, norm in enumerate(normalized):
        if norm in FILLER_WORDS and not used[i]:
            counts[norm] = counts.get(norm, 0) + 1
            occurrences.append({"word": norm, "time": words[i]["start"]})

    occurrences.sort(key=lambda o: o["time"])
    span_minutes = (words[-1]["end"] - words[0]["start"]) / 60 if words else 0
    total = len(occurrences)
    return {
        "total": total,
        "per_minute": round(total / span_minutes, 1) if span_minutes > 0 else None,
        "counts": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
        "occurrences": occurrences,
    }


def compute_energy(samples, sample_rate: int) -> dict:
    """RMS loudness over time: variation summary + a bounded timeline."""
    import numpy as np

    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    window = max(1, int(sample_rate * ENERGY_WINDOW_SECONDS))
    n_windows = max(1, samples.size // window)
    frames = samples[: n_windows * window].reshape(n_windows, -1)
    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    times = (np.arange(n_windows) + 0.5) * (frames.shape[1] / sample_rate)

    # Keep the timeline sent to the LLM (and stored) a bounded size.
    if n_windows > MAX_ENERGY_POINTS:
        factor = -(-n_windows // MAX_ENERGY_POINTS)  # ceil division
        pad = (-n_windows) % factor
        rms_groups = np.pad(rms, (0, pad), mode="edge").reshape(-1, factor)
        time_groups = np.pad(times, (0, pad), mode="edge").reshape(-1, factor)
        rms, times = rms_groups.mean(axis=1), time_groups.mean(axis=1)

    mean = float(rms.mean())
    quietest, loudest = int(rms.argmin()), int(rms.argmax())
    return {
        "rms_mean": round(mean, 4),
        "rms_std": round(float(rms.std()), 4),
        "variation_coefficient": round(float(rms.std()) / mean, 3) if mean > 0 else None,
        "quietest": {"time": round(float(times[quietest]), 1), "rms": round(float(rms[quietest]), 4)},
        "loudest": {"time": round(float(times[loudest]), 1), "rms": round(float(rms[loudest]), 4)},
        "timeline": [
            {"time": round(float(t), 1), "rms": round(float(r), 4)}
            for t, r in zip(times, rms)
        ],
    }


def compute_voice_metrics(
    words: list[dict], samples, sample_rate: int, duration_seconds: float | None
) -> dict:
    """Derive all local voice metrics from word timestamps + audio samples."""
    pace, pauses = compute_pace_and_pauses(words)
    return {
        "duration_seconds": duration_seconds,
        "pace": pace,
        "pauses": pauses,
        "filler_words": compute_filler_words(words),
        "energy": compute_energy(samples, sample_rate),
    }


def analyze_voice_metrics(metrics: dict) -> dict:
    """Send computed metrics (never audio) to the Claude API; return the
    interpretive narrative + timestamped moments.

    Tests monkeypatch this function to avoid real API calls.
    """
    import anthropic

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=8000,
        system=VOICE_SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": "Here are the computed voice metrics:\n\n"
                + json.dumps(metrics, indent=2),
            }
        ],
    )
    reply = "".join(
        block.text for block in response.content if block.type == "text"
    )
    parsed = extract_json(reply)
    if not isinstance(parsed.get("narrative"), str) or not parsed["narrative"]:
        raise ValueError("Model reply did not contain a 'narrative' string.")
    moments = parsed.get("moments")
    return {
        "narrative": parsed["narrative"],
        "moments": moments if isinstance(moments, list) else [],
    }


def voice_analysis_to_dict(row: sqlite3.Row) -> dict:
    narrative = json.loads(row["narrative_json"])
    return {
        "session_id": row["session_id"],
        "created_at": row["created_at"],
        "metrics": json.loads(row["metrics_json"]),
        "narrative": narrative["narrative"],
        "moments": narrative["moments"],
    }


@app.post("/api/sessions/{session_id}/analyze-voice")
def analyze_session_voice(session_id: str) -> dict:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
    if row is None or not Path(row["stored_path"]).is_file():
        raise HTTPException(status_code=404, detail="Recording not found.")

    # Fail fast before spending minutes on transcription.
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise HTTPException(
            status_code=500,
            detail="ANTHROPIC_API_KEY is not set. The voice & tone narrative "
            "uses the Anthropic Claude API — export ANTHROPIC_API_KEY and "
            "restart the server to enable voice analysis.",
        )

    path = Path(row["stored_path"])
    try:
        words = transcribe_with_word_timestamps(path)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Transcription failed: {exc}"
        ) from exc
    if not words:
        raise HTTPException(
            status_code=422,
            detail="No speech could be transcribed from this recording.",
        )

    try:
        samples = load_audio_samples(path)
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Audio decoding failed: {exc}"
        ) from exc

    metrics = compute_voice_metrics(
        words, samples, AUDIO_SAMPLE_RATE, row["duration_seconds"]
    )

    try:
        narrative = analyze_voice_metrics(metrics)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Voice analysis failed: {exc}"
        ) from exc

    record = {
        "session_id": session_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics_json": json.dumps(metrics),
        "narrative_json": json.dumps(narrative),
    }
    with get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO voice_analyses VALUES "
            "(:session_id, :created_at, :metrics_json, :narrative_json)",
            record,
        )

    return {
        "session_id": session_id,
        "created_at": record["created_at"],
        "metrics": metrics,
        "narrative": narrative["narrative"],
        "moments": narrative["moments"],
    }


@app.get("/api/sessions/{session_id}/voice-analysis")
def get_voice_analysis(session_id: str) -> dict:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM voice_analyses WHERE session_id = ?", (session_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(
            status_code=404, detail="No voice analysis found for this session."
        )
    return voice_analysis_to_dict(row)


# --- Phase 4: body language analysis -----------------------------------------
#
# Landmark extraction is local and free: video frames are decoded with
# faster-whisper's bundled PyAV and run through MediaPipe Holistic (face,
# hands, pose) at a sparse sample rate. Raw frames NEVER leave the machine and
# are NEVER sent to any LLM — only numeric landmark-derived signals (expression
# ratios, gesture movement, posture geometry) are summarized per time window
# and sent to the Claude API for the interpretive narrative.

BODY_SAMPLE_FPS = 1.0  # frames analyzed per second of video
MIN_BODY_WINDOW_SECONDS = 5.0
MAX_BODY_TIMELINE_POINTS = 120  # same cap as the Phase 3 energy timeline
POSE_VISIBILITY_THRESHOLD = 0.5
SMILE_SCORE_THRESHOLD = 0.02  # mouth-corner lift (fraction of face height)
FROWN_SCORE_THRESHOLD = -0.01

# MediaPipe Tasks holistic model (~14 MB): downloaded once on first body
# analysis and cached, like the Whisper model. Override the cache location
# with INTERVIEW_COACH_MP_MODEL.
MP_HOLISTIC_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
    "holistic_landmarker/float16/latest/holistic_landmarker.task"
)
MP_MODEL_PATH = Path(
    os.environ.get(
        "INTERVIEW_COACH_MP_MODEL",
        Path.home() / ".cache" / "interview-coach" / "holistic_landmarker.task",
    )
)

# FaceMesh landmark indices used for the expression geometry.
_FACE_MOUTH_LEFT, _FACE_MOUTH_RIGHT = 61, 291
_FACE_LIP_TOP, _FACE_LIP_BOTTOM = 13, 14
_FACE_LEFT, _FACE_RIGHT = 234, 454
_FACE_FOREHEAD, _FACE_CHIN = 10, 152
_FACE_LEFT_BROW, _FACE_RIGHT_BROW = 105, 334
_FACE_LEFT_EYE, _FACE_RIGHT_EYE = 159, 386

# Pose landmark indices (MediaPipe Pose).
_POSE_NOSE, _POSE_LEFT_SHOULDER, _POSE_RIGHT_SHOULDER = 0, 11, 12

BODY_SYSTEM_PROMPT = """\
You are an experienced interview coach. You are given objective body-language
signals computed locally from a candidate's recorded interview video using
MediaPipe landmark detection (you are NOT given any images or video — only
numbers derived from landmark geometry). All positions are in normalized image
coordinates (0..1, y increases downward); all timestamps are seconds from the
start of the recording. The signals are:
- expression: "smile_score" is mouth-corner lift as a fraction of face height
  (clearly positive = smiling, near zero = neutral, negative = corners turned
  down); "brow_raise" is eyebrow-to-eye distance as a fraction of face height
  (higher = raised brows / more animated); "mouth_open" similarly normalized.
- gesture: "gesture_activity" is hand (wrist) movement speed in normalized
  image widths per second (0 = hands still, ~0.1+ = actively gesturing);
  "hands_visible_pct" is how often at least one hand is in frame.
- posture: "shoulder_tilt_deg" is the shoulder line's deviation from
  horizontal; "head_drop" is nose height relative to the shoulder midpoint in
  shoulder-widths (a session-over-session INCREASE means the head moved down /
  toward the shoulders — slouching or looking down); "sway" is side-to-side
  drift of the shoulder midpoint within a window (higher = fidgeting/swaying).
- detection percentages show how often a face/pose/hands were visible at all.

Respond with ONLY a JSON object (no markdown fences, no commentary) with this
exact shape:
{
  "narrative": "a few paragraphs, written directly to the candidate, interpreting what their facial expressions, hand gestures, and posture likely conveyed to an interviewer (warmth, engagement, nervousness, stiffness, confidence), and how to improve",
  "moments": [
    {
      "timestamp": "M:SS",
      "kind": "helped" or "hurt",
      "observation": "what the body language did at this moment and how it likely read to the interviewer",
      "fix": "one concrete, actionable way to keep or fix it"
    }
  ]
}

Ground every claim in the numbers provided and cite specific moments from the
timeline. Include the most notable helped/hurt moments (roughly 3-8), in
chronological order. Be measured: these are geometric proxies, so describe
tendencies ("you appeared to...", "this likely read as...") rather than
certainties."""


def _landmark_xy(landmarks, index: int) -> tuple[float, float]:
    lm = landmarks[index]
    return lm.x, lm.y


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def _face_signals(landmarks) -> dict | None:
    """Expression proxies from FaceMesh landmark geometry (no pixels)."""
    face_height = _dist(
        _landmark_xy(landmarks, _FACE_FOREHEAD), _landmark_xy(landmarks, _FACE_CHIN)
    )
    face_width = _dist(
        _landmark_xy(landmarks, _FACE_LEFT), _landmark_xy(landmarks, _FACE_RIGHT)
    )
    if face_height <= 0 or face_width <= 0:
        return None
    lip_top = _landmark_xy(landmarks, _FACE_LIP_TOP)
    lip_bottom = _landmark_xy(landmarks, _FACE_LIP_BOTTOM)
    corner_l = _landmark_xy(landmarks, _FACE_MOUTH_LEFT)
    corner_r = _landmark_xy(landmarks, _FACE_MOUTH_RIGHT)
    mouth_center_y = (lip_top[1] + lip_bottom[1]) / 2
    corners_y = (corner_l[1] + corner_r[1]) / 2
    brow_raise = (
        abs(landmarks[_FACE_LEFT_BROW].y - landmarks[_FACE_LEFT_EYE].y)
        + abs(landmarks[_FACE_RIGHT_BROW].y - landmarks[_FACE_RIGHT_EYE].y)
    ) / 2
    return {
        # y grows downward, so corners above mouth center => positive lift.
        "smile": round((mouth_center_y - corners_y) / face_height, 4),
        "mouth_open": round(_dist(lip_top, lip_bottom) / face_height, 4),
        "mouth_width": round(_dist(corner_l, corner_r) / face_width, 4),
        "brow_raise": round(brow_raise / face_height, 4),
    }


def _pose_signals(landmarks) -> dict | None:
    """Nose + shoulder positions when both shoulders are confidently visible."""
    left, right = landmarks[_POSE_LEFT_SHOULDER], landmarks[_POSE_RIGHT_SHOULDER]
    for shoulder in (left, right):
        visibility = getattr(shoulder, "visibility", None)
        if visibility is not None and visibility < POSE_VISIBILITY_THRESHOLD:
            return None
    nose = landmarks[_POSE_NOSE]
    return {
        "nose": [round(nose.x, 4), round(nose.y, 4)],
        "left_shoulder": [round(left.x, 4), round(left.y, 4)],
        "right_shoulder": [round(right.x, 4), round(right.y, 4)],
    }


def _get_holistic_model_path() -> Path:
    """Download and cache the MediaPipe holistic .task model on first use."""
    if not MP_MODEL_PATH.is_file():
        import urllib.request

        MP_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = MP_MODEL_PATH.with_suffix(".download")
        urllib.request.urlretrieve(MP_HOLISTIC_MODEL_URL, tmp_path)
        tmp_path.replace(MP_MODEL_PATH)
    return MP_MODEL_PATH


def extract_body_landmarks(path: Path, sample_fps: float = BODY_SAMPLE_FPS) -> list[dict]:
    """Run MediaPipe holistic landmarking over sparsely sampled video frames,
    locally.

    Returns one dict per sampled frame with numeric landmark-derived signals:
    {"time", "face": {...}|None, "hands": {"left": [x,y]|None, "right": ...},
    "pose": {...}|None}. Raw frames never leave this function. Tests
    monkeypatch this function so mediapipe is never imported or downloaded.
    """
    import av
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision as mp_vision

    options = mp_vision.HolisticLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(
            model_asset_path=str(_get_holistic_model_path())
        ),
        running_mode=mp_vision.RunningMode.IMAGE,
    )

    def wrist_xy(hand_landmarks):
        if not hand_landmarks:
            return None
        wrist = hand_landmarks[0]
        return [round(wrist.x, 4), round(wrist.y, 4)]

    interval = 1.0 / max(sample_fps, 0.01)
    frames: list[dict] = []
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("This recording has no video stream.")
        stream = container.streams.video[0]
        with mp_vision.HolisticLandmarker.create_from_options(options) as landmarker:
            next_time = 0.0
            for frame in container.decode(stream):
                t = frame.time
                if t is None or t + 1e-6 < next_time:
                    continue
                next_time = t + interval
                # PyAV frames can be row-padded (non-contiguous); MediaPipe
                # silently misreads that memory, so force a contiguous copy.
                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(frame.to_ndarray(format="rgb24")),
                )
                result = landmarker.detect(image)
                frames.append(
                    {
                        "time": round(t, 2),
                        "face": _face_signals(result.face_landmarks)
                        if result.face_landmarks
                        else None,
                        "hands": {
                            "left": wrist_xy(result.left_hand_landmarks),
                            "right": wrist_xy(result.right_hand_landmarks),
                        },
                        "pose": _pose_signals(result.pose_landmarks)
                        if result.pose_landmarks
                        else None,
                    }
                )
    return frames


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _std(values: list[float]) -> float | None:
    if not values:
        return None
    mean = sum(values) / len(values)
    return (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5


def _round_opt(value: float | None, digits: int = 4) -> float | None:
    return round(value, digits) if value is not None else None


def _expression_label(smile_score: float | None) -> str:
    if smile_score is None:
        return "no face"
    if smile_score > SMILE_SCORE_THRESHOLD:
        return "smiling"
    if smile_score < FROWN_SCORE_THRESHOLD:
        return "frowning"
    return "neutral"


def _gesture_speeds(frames: list[dict]) -> list[dict]:
    """Wrist movement speed between consecutive sampled frames.

    Returns [{"time", "speed"}] where speed is normalized image units per
    second, averaged over whichever hands are visible in both frames.
    """
    speeds = []
    for prev, cur in zip(frames, frames[1:]):
        dt = cur["time"] - prev["time"]
        if dt <= 0:
            continue
        per_hand = []
        for side in ("left", "right"):
            a, b = prev["hands"].get(side), cur["hands"].get(side)
            if a and b:
                per_hand.append(_dist(a, b) / dt)
        if per_hand:
            speeds.append({"time": cur["time"], "speed": sum(per_hand) / len(per_hand)})
    return speeds


def _posture_signals(pose: dict) -> dict:
    """Per-frame posture geometry from nose + shoulder positions."""
    (lx, ly), (rx, ry) = pose["left_shoulder"], pose["right_shoulder"]
    _nose_x, nose_y = pose["nose"]
    mid_x, mid_y = (lx + rx) / 2, (ly + ry) / 2
    width = _dist((lx, ly), (rx, ry))
    # Shoulder-line angle folded into (-90, 90]: the person's left shoulder is
    # usually on the image's right, so the raw atan2 of a level line is ~180°.
    tilt = math.degrees(math.atan2(ry - ly, rx - lx))
    if tilt > 90:
        tilt -= 180
    elif tilt <= -90:
        tilt += 180
    return {
        "tilt_deg": tilt,
        # y grows downward: a larger value means the nose sits lower relative
        # to the shoulders (slouching / looking down).
        "head_drop": (nose_y - mid_y) / width if width > 0 else 0.0,
        "mid_x": mid_x,
    }


def compute_body_metrics(frames: list[dict], duration_seconds: float | None) -> dict:
    """Aggregate per-frame landmark signals into a compact windowed summary.

    Pure local math over the numeric signals returned by
    extract_body_landmarks — nothing here touches pixels or the network.
    """
    n = len(frames)
    face_frames = [f for f in frames if f["face"]]
    pose_frames = [f for f in frames if f["pose"]]
    hand_frames = [f for f in frames if f["hands"].get("left") or f["hands"].get("right")]

    span_start = frames[0]["time"]
    span_end = max(frames[-1]["time"], span_start + 1e-9)
    span = span_end - span_start
    window_seconds = max(MIN_BODY_WINDOW_SECONDS, span / MAX_BODY_TIMELINE_POINTS)
    n_windows = min(
        MAX_BODY_TIMELINE_POINTS, max(1, math.ceil(span / window_seconds - 1e-9))
    )

    def window_index(time: float) -> int:
        return min(int((time - span_start) / window_seconds), n_windows - 1)

    speeds = _gesture_speeds(frames)
    postures = [(f["time"], _posture_signals(f["pose"])) for f in pose_frames]

    buckets: list[list[dict]] = [[] for _ in range(n_windows)]
    for f in frames:
        buckets[window_index(f["time"])].append(f)

    windows = []
    for i, w_frames in enumerate(buckets):
        if not w_frames:
            continue
        t0 = span_start + i * window_seconds
        t1 = min(t0 + window_seconds, span_end)
        smiles = [f["face"]["smile"] for f in w_frames if f["face"]]
        w_speeds = [s["speed"] for s in speeds if window_index(s["time"]) == i]
        w_post = [p for pt_, p in postures if window_index(pt_) == i]
        w_hands = [
            f for f in w_frames
            if f["hands"].get("left") or f["hands"].get("right")
        ]
        smile_mean = _mean(smiles)
        windows.append(
            {
                "start": round(t0, 1),
                "end": round(t1, 1),
                "expression": _expression_label(smile_mean),
                "smile_score": _round_opt(smile_mean),
                "brow_raise": _round_opt(
                    _mean([f["face"]["brow_raise"] for f in w_frames if f["face"]])
                ),
                "gesture_activity": _round_opt(_mean(w_speeds)),
                "hands_visible_pct": round(len(w_hands) / len(w_frames) * 100, 1),
                "shoulder_tilt_deg": _round_opt(
                    _mean([p["tilt_deg"] for p in w_post]), 1
                ),
                "head_drop": _round_opt(_mean([p["head_drop"] for p in w_post])),
                "sway": _round_opt(_std([p["mid_x"] for p in w_post])),
            }
        )

    smile_scores = [f["face"]["smile"] for f in face_frames]
    speed_values = [s["speed"] for s in speeds]
    head_drops = [p["head_drop"] for _, p in postures]
    tilts = [p["tilt_deg"] for _, p in postures]
    most_active = max(speeds, key=lambda s: s["speed"], default=None)

    return {
        "duration_seconds": duration_seconds,
        "frames_sampled": n,
        "sample_fps": BODY_SAMPLE_FPS,
        "window_seconds": round(window_seconds, 1),
        "detection": {
            "face_pct": round(len(face_frames) / n * 100, 1),
            "pose_pct": round(len(pose_frames) / n * 100, 1),
            "any_hand_pct": round(len(hand_frames) / n * 100, 1),
        },
        "expression": {
            "smile_score_mean": _round_opt(_mean(smile_scores)),
            "smile_score_std": _round_opt(_std(smile_scores)),
            "smiling_pct": round(
                sum(1 for s in smile_scores if s > SMILE_SCORE_THRESHOLD)
                / len(smile_scores) * 100, 1,
            ) if smile_scores else None,
            "frowning_pct": round(
                sum(1 for s in smile_scores if s < FROWN_SCORE_THRESHOLD)
                / len(smile_scores) * 100, 1,
            ) if smile_scores else None,
        },
        "gesture": {
            "activity_mean": _round_opt(_mean(speed_values)),
            "activity_std": _round_opt(_std(speed_values)),
            "hands_visible_pct": round(len(hand_frames) / n * 100, 1),
            "most_active": (
                {"time": round(most_active["time"], 1),
                 "speed": round(most_active["speed"], 4)}
                if most_active else None
            ),
        },
        "posture": {
            "shoulder_tilt_mean_deg": _round_opt(_mean(tilts), 1),
            "shoulder_tilt_std_deg": _round_opt(_std(tilts), 1),
            "head_drop_mean": _round_opt(_mean(head_drops)),
            "head_drop_std": _round_opt(_std(head_drops)),
            "sway_overall": _round_opt(_std([p["mid_x"] for _, p in postures])),
        },
        "timeline": windows,
    }


def analyze_body_metrics(metrics: dict) -> dict:
    """Send the computed landmark summary (never video/images) to the Claude
    API; return the interpretive narrative + timestamped moments.

    Tests monkeypatch this function to avoid real API calls.
    """
    import anthropic

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=8000,
        system=BODY_SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": "Here are the computed body-language signals:\n\n"
                + json.dumps(metrics, indent=2),
            }
        ],
    )
    reply = "".join(
        block.text for block in response.content if block.type == "text"
    )
    parsed = extract_json(reply)
    if not isinstance(parsed.get("narrative"), str) or not parsed["narrative"]:
        raise ValueError("Model reply did not contain a 'narrative' string.")
    moments = parsed.get("moments")
    return {
        "narrative": parsed["narrative"],
        "moments": moments if isinstance(moments, list) else [],
    }


def body_analysis_to_dict(row: sqlite3.Row) -> dict:
    narrative = json.loads(row["narrative_json"])
    return {
        "session_id": row["session_id"],
        "created_at": row["created_at"],
        "metrics": json.loads(row["metrics_json"]),
        "narrative": narrative["narrative"],
        "moments": narrative["moments"],
    }


@app.post("/api/sessions/{session_id}/analyze-body")
def analyze_session_body(session_id: str) -> dict:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
    if row is None or not Path(row["stored_path"]).is_file():
        raise HTTPException(status_code=404, detail="Recording not found.")

    if not row["file_type"].startswith("video/"):
        raise HTTPException(
            status_code=422,
            detail="Body language analysis needs a video recording; this "
            "session is audio-only.",
        )

    # Fail fast before spending minutes on landmark extraction.
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise HTTPException(
            status_code=500,
            detail="ANTHROPIC_API_KEY is not set. The body language narrative "
            "uses the Anthropic Claude API — export ANTHROPIC_API_KEY and "
            "restart the server to enable body language analysis.",
        )

    try:
        frames = extract_body_landmarks(Path(row["stored_path"]))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Landmark extraction failed: {exc}"
        ) from exc
    if not any(
        f["face"] or f["pose"] or f["hands"].get("left") or f["hands"].get("right")
        for f in frames
    ):
        raise HTTPException(
            status_code=422,
            detail="No person could be detected in this video.",
        )

    metrics = compute_body_metrics(frames, row["duration_seconds"])

    try:
        narrative = analyze_body_metrics(metrics)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Body language analysis failed: {exc}"
        ) from exc

    record = {
        "session_id": session_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics_json": json.dumps(metrics),
        "narrative_json": json.dumps(narrative),
    }
    with get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO body_analyses VALUES "
            "(:session_id, :created_at, :metrics_json, :narrative_json)",
            record,
        )

    return {
        "session_id": session_id,
        "created_at": record["created_at"],
        "metrics": metrics,
        "narrative": narrative["narrative"],
        "moments": narrative["moments"],
    }


@app.get("/api/sessions/{session_id}/body-analysis")
def get_body_analysis(session_id: str) -> dict:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM body_analyses WHERE session_id = ?", (session_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(
            status_code=404, detail="No body language analysis found for this session."
        )
    return body_analysis_to_dict(row)


# --- Phase 5: combined final report -------------------------------------------
#
# Pure synthesis over the already-stored Phase 2–4 outputs: the per-question
# Q&A review, the voice & tone narrative + key metrics, and the body language
# narrative + key metrics are combined by one Claude call into a single
# structured report. Nothing is re-transcribed or re-extracted — raw audio and
# video never enter this step, only the text/JSON results generated earlier.

FINAL_REPORT_SYSTEM_PROMPT = """\
You are an experienced interview coach writing the final combined review of a
candidate's recorded practice interview. You are given three already-completed
analyses of the same session: (1) a per-question Q&A review of what was asked
and how it was answered, (2) a voice & tone analysis (pace, pauses, filler
words, energy) with a narrative and timestamped moments, and (3) a body
language analysis (expressions, gestures, posture, derived from landmark
geometry) with a narrative and timestamped moments.

Synthesize them into ONE report the candidate would actually read the night
before a real interview. Weigh content (Q&A) most heavily, then delivery.
Where the analyses reinforce each other (e.g. hesitant answers + long pauses +
closed posture), say so — cross-referencing is the whole point of this report.

Respond with ONLY a JSON object (no markdown fences, no commentary) with this
exact shape:
{
  "overall_score": <integer 1-10, honest, where 5 is a middling real-world interview performance>,
  "overall_impression": "3-5 sentences, written directly to the candidate, on the overall impression an interviewer would walk away with and why",
  "strengths": ["the candidate's top strengths across content and delivery — specific, evidenced by the analyses", "..."],
  "top_fixes": [
    {
      "fix": "short imperative title of the single change to make",
      "why": "what it's costing them right now, citing evidence from the analyses",
      "how": "concrete, practicable way to work on it before the real interview"
    }
  ],
  "sections": {
    "qa": {"headline": "one-sentence verdict on answer content/structure", "review": "a short paragraph summarizing the Q&A findings"},
    "voice": {"headline": "one-sentence verdict on vocal delivery", "review": "a short paragraph summarizing the voice & tone findings"},
    "body": {"headline": "one-sentence verdict on body language", "review": "a short paragraph summarizing the body language findings"}
  }
}

"top_fixes" must contain EXACTLY the 3 highest-impact fixes, most impactful
first. "strengths" should have 3-5 entries. Ground everything in the provided
analyses (quote or reference specific questions/timestamps where useful) and
never invent observations that aren't supported by them."""


def _final_report_input(qa: dict, voice: dict, body: dict) -> dict:
    """Compact the three stored analyses for the synthesis call.

    Narratives, moments, and the full per-question review go through as-is;
    bulky raw material (full transcript, energy/body timelines, per-chunk
    pace) is reduced to the headline numbers so the call stays cheap.
    """
    voice_metrics = voice.get("metrics") or {}
    pace = voice_metrics.get("pace") or {}
    pauses = voice_metrics.get("pauses") or {}
    fillers = voice_metrics.get("filler_words") or {}
    energy = voice_metrics.get("energy") or {}
    body_metrics = body.get("metrics") or {}
    return {
        "qa_review": {"questions": qa.get("questions", [])},
        "voice_analysis": {
            "narrative": voice.get("narrative"),
            "moments": voice.get("moments", []),
            "key_metrics": {
                "overall_wpm": pace.get("overall_wpm"),
                "long_pauses": {
                    "count": pauses.get("count"),
                    "total_seconds": pauses.get("total_seconds"),
                },
                "filler_words": {
                    "total": fillers.get("total"),
                    "per_minute": fillers.get("per_minute"),
                    "counts": fillers.get("counts"),
                },
                "energy_variation_coefficient": energy.get("variation_coefficient"),
            },
        },
        "body_language_analysis": {
            "narrative": body.get("narrative"),
            "moments": body.get("moments", []),
            "key_metrics": {
                "detection": body_metrics.get("detection"),
                "expression": body_metrics.get("expression"),
                "gesture": body_metrics.get("gesture"),
                "posture": body_metrics.get("posture"),
            },
        },
    }


def synthesize_final_report(qa: dict, voice: dict, body: dict) -> dict:
    """Send the three stored analyses (never raw media) to the Claude API;
    return the combined structured report.

    Tests monkeypatch this function to avoid real API calls.
    """
    import anthropic

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=8000,
        system=FINAL_REPORT_SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": "Here are the three completed analyses of the "
                "session:\n\n" + json.dumps(_final_report_input(qa, voice, body), indent=2),
            }
        ],
    )
    reply = "".join(
        block.text for block in response.content if block.type == "text"
    )
    parsed = extract_json(reply)
    impression = parsed.get("overall_impression")
    if not isinstance(impression, str) or not impression:
        raise ValueError("Model reply did not contain an 'overall_impression' string.")
    sections = parsed.get("sections")
    if not isinstance(sections, dict):
        raise ValueError("Model reply did not contain a 'sections' object.")
    score = parsed.get("overall_score")
    return {
        "overall_score": score if isinstance(score, (int, float)) else None,
        "overall_impression": impression,
        "strengths": parsed.get("strengths")
        if isinstance(parsed.get("strengths"), list) else [],
        "top_fixes": parsed.get("top_fixes")
        if isinstance(parsed.get("top_fixes"), list) else [],
        "sections": sections,
    }


def final_report_to_dict(row: sqlite3.Row) -> dict:
    return {
        "session_id": row["session_id"],
        "created_at": row["created_at"],
        "report": json.loads(row["report_json"]),
    }


@app.post("/api/sessions/{session_id}/final-report")
def generate_final_report(session_id: str) -> dict:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        qa_row = conn.execute(
            "SELECT * FROM analyses WHERE session_id = ?", (session_id,)
        ).fetchone()
        voice_row = conn.execute(
            "SELECT * FROM voice_analyses WHERE session_id = ?", (session_id,)
        ).fetchone()
        body_row = conn.execute(
            "SELECT * FROM body_analyses WHERE session_id = ?", (session_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Recording not found.")

    # The final report only synthesizes the already-stored Phase 2-4 results;
    # it never triggers them itself — each is a slow (and, for the narrative,
    # paid) step the user should run deliberately.
    missing = []
    if qa_row is None:
        missing.append("Q&A analysis (POST /api/sessions/{id}/analyze)")
    if voice_row is None:
        missing.append("voice & tone analysis (POST /api/sessions/{id}/analyze-voice)")
    if body_row is None:
        missing.append("body language analysis (POST /api/sessions/{id}/analyze-body)")
    if missing:
        raise HTTPException(
            status_code=409,
            detail="The final report combines the three analyses, which must "
            "be run first. Missing for this session: "
            + "; ".join(missing)
            + ". Run the missing analyses, then generate the report again.",
        )

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise HTTPException(
            status_code=500,
            detail="ANTHROPIC_API_KEY is not set. The final report synthesis "
            "uses the Anthropic Claude API — export ANTHROPIC_API_KEY and "
            "restart the server to enable final reports.",
        )

    try:
        report = synthesize_final_report(
            analysis_to_dict(qa_row),
            voice_analysis_to_dict(voice_row),
            body_analysis_to_dict(body_row),
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Final report generation failed: {exc}"
        ) from exc

    record = {
        "session_id": session_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "report_json": json.dumps(report),
    }
    with get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO final_reports VALUES "
            "(:session_id, :created_at, :report_json)",
            record,
        )

    return {
        "session_id": session_id,
        "created_at": record["created_at"],
        "report": report,
    }


@app.get("/api/sessions/{session_id}/final-report")
def get_final_report(session_id: str) -> dict:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM final_reports WHERE session_id = ?", (session_id,)
        ).fetchone()
    if row is None:
        raise HTTPException(
            status_code=404, detail="No final report found for this session."
        )
    return final_report_to_dict(row)
