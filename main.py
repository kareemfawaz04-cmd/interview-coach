"""interview-coach — Phase 1: upload / record / store / list / playback.

Local-only, single-user FastAPI app. Recordings are stored on disk under
storage/recordings/ and metadata is kept in a local SQLite database.
"""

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
