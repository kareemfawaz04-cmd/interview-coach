"""interview-coach — Phases 1–3: upload/record/playback + Q&A analysis
+ voice & tone analysis.

Local-only, single-user FastAPI app. Recordings are stored on disk under
storage/recordings/ and metadata is kept in a local SQLite database.
Transcription and voice signal processing (pace, pauses, filler words,
energy) run locally (faster-whisper + numpy); the Q&A review and the
voice-narrative steps use the Anthropic Claude API (requires
ANTHROPIC_API_KEY) — text/metrics only, never audio.
"""

import json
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


def analyze_transcript(transcript: str) -> list[dict]:
    """Send the transcript to the Claude API; return the per-question review.

    Tests monkeypatch this function to avoid real API calls.
    """
    import anthropic

    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env
    response = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=8000,
        system=ANALYSIS_SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Here is the interview transcript:\n\n{transcript}",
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

    try:
        transcript = transcribe_recording(Path(row["stored_path"]))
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

    try:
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

    return {
        "session_id": session_id,
        "created_at": record["created_at"],
        "transcript": transcript,
        "questions": questions,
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
