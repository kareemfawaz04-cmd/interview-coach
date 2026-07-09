# Interview Coach

A local-only, single-user web app for practicing and reviewing interviews. The
long-term goal is an interview analysis coach built in phases — later phases
will add voice/tone and body-language feedback. This repository currently
implements **Phases 1 and 2**.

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

## Phase 2 — Q&A transcription & analysis ✅ done

- **Transcription is local and free**: audio is transcribed on-device with
  [faster-whisper](https://github.com/SYSTRAN/faster-whisper) — no audio ever
  leaves your machine. The Whisper model (default: `base`, ~150 MB) is
  downloaded automatically on first analysis and cached; override with
  `INTERVIEW_COACH_WHISPER_MODEL` (e.g. `small` for better accuracy, slower).
- **Q&A review uses the Anthropic Claude API** (text-only — the transcript is
  sent, never the audio/video). Claude segments the transcript into
  interviewer questions vs. your answers, and writes a per-question review:
  what was asked, what you did well, what was weak, what a stronger answer
  would have said, and concrete improvement tips.
- Each session in the list has an **Analyze** button; results are stored in
  the local SQLite DB and displayed inline (re-shown instantly on later
  clicks, with a Re-analyze option).

### Endpoints

- `POST /api/sessions/{id}/analyze` — transcribe the recording, run the Claude
  Q&A review, store and return the result
  (`{session_id, created_at, transcript, questions: [...]}`).
- `GET /api/sessions/{id}/analysis` — return the stored analysis for a
  session (404 if it hasn't been analyzed yet).

### ANTHROPIC_API_KEY required for analysis

The analysis step calls the Claude API and needs an API key in the
environment (get one at <https://console.anthropic.com>):

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

Without it, `POST …/analyze` returns a clear 500 error (uploads, recording,
and playback still work). API usage is text-only and costs pennies per
session. The Claude model defaults to `claude-sonnet-5`; override with
`INTERVIEW_COACH_CLAUDE_MODEL`.

## Install

Requires Python 3.10+. `ffprobe` (part of ffmpeg) is optional but enables
duration detection (transcription does not need system ffmpeg — faster-whisper
bundles its own decoder).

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
main.py                 FastAPI backend (upload/list/stream + analyze endpoints)
static/index.html       Frontend (vanilla HTML/CSS/JS)
storage/recordings/     Stored media files (gitignored)
storage/sessions.db     SQLite metadata + analyses store (gitignored)
tests/test_smoke.py     Phase 1 smoke tests
tests/test_analysis.py  Phase 2 analysis endpoint tests (whisper/Claude stubbed)
```
