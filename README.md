# Interview Coach

A local-only, single-user web app for practicing and reviewing interviews. The
long-term goal is an interview analysis coach built in phases — later phases
will add transcription and delivery feedback. This repository currently
implements **Phase 1**.

> ## ⚠️ Consent & Legality Disclaimer
>
> Recording calls or meetings without consent may be **illegal in some
> jurisdictions**. You are **solely responsible** for obtaining consent from
> all parties before recording anyone. This tool stores recordings only on
> your own machine, but the legal responsibility for what you record is yours.

## Phase 1 — upload / record / store / list / playback

- Upload existing recordings (`.mp4`, `.mov`, `.webm`, `.m4a`, `.mp3`, `.wav`).
- Record directly in the browser (webcam + microphone via MediaRecorder).
- Recordings are stored on disk under `storage/recordings/`, with metadata
  (filename, timestamp, type, best-effort duration via `ffprobe`) in a local
  SQLite database (`storage/sessions.db`).
- A session list on the homepage with inline playback.
- Uploads are limited to 2 GB and to the file types listed above.

No transcription or analysis yet — that's later phases.

## Install

Requires Python 3.10+. `ffprobe` (part of ffmpeg) is optional but enables
duration detection.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
uvicorn main:app --reload
```

Then open <http://127.0.0.1:8000>. Everything stays on your machine — there is
no external service and no authentication (single local user assumed).

Note: browsers only allow camera/microphone access on `localhost` or HTTPS, so
in-browser recording works when you open the app via `127.0.0.1`/`localhost`.

## Tests

```bash
pytest
```

## Layout

```
main.py               FastAPI backend (upload, list, stream endpoints)
static/index.html     Frontend (vanilla HTML/CSS/JS)
storage/recordings/   Stored media files (gitignored)
storage/sessions.db   SQLite metadata store (gitignored)
tests/test_smoke.py   Smoke tests
```
