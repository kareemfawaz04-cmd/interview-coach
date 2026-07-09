# Interview Coach — Project Plan & Status

A local-only, single-user web app for uploading or recording interview/meeting
videos and getting an AI-generated coaching review: what was asked, how you
answered, how you sounded, how you looked, and a final combined report.

**Stack:** Python (FastAPI) backend + vanilla HTML/CSS/JS frontend. No heavy
JS framework, no build step. Local storage only (no cloud). Single user, no
auth/multi-tenant concerns.

**Cost policy:** default to free/local processing wherever a viable local
option exists (local Whisper, local MediaPipe, etc.). Only use a paid API
where there's no good local alternative (e.g. the LLM reasoning steps that
turn raw transcripts/landmarks into written coaching feedback). Any new paid
API must be flagged to the user before it's used, with the cost tradeoff
explained.

**Workflow rules:**
- Build in phases. Complete, test, and commit/push each phase before starting
  the next.
- Check in with the user before starting each new phase.
- If a phase is technically hard or has a real cost tradeoff, surface it
  before building — don't silently choose.
- Coding work is delegated to Claude Code CLI (runs on the user's Claude Pro
  subscription) rather than written directly, to conserve API token spend.
  Every phase's output is independently re-verified (tests re-run, server
  actually booted and hit) rather than trusting the CLI's self-report.

---

## Phase 1 — Upload & foundation — ✅ DONE (committed & pushed)

**Repo:** https://github.com/kareemfawaz04-cmd/interview-coach
**Commit:** `7e08791` — "Phase 1: upload/record/store/list/playback foundation"

Built:
- FastAPI backend (`main.py`):
  - `POST /api/upload` — accepts video/audio file, validates type/size
    (2GB cap), stores under `storage/recordings/` with a UUID filename,
    records metadata (id, original filename, stored path, upload
    timestamp, file type, best-effort duration via ffprobe) in a local
    SQLite DB (`storage/sessions.db`).
  - `GET /api/sessions` — lists past sessions (metadata), newest first.
  - `GET /api/recordings/{id}` — streams a stored recording back
    (range-request support for seeking/playback).
  - Storage location overridable via `INTERVIEW_COACH_STORAGE` env var
    (used by tests to avoid touching real storage).
- Frontend (`static/index.html`): single vanilla HTML/CSS/JS page —
  consent/legality disclaimer banner pinned at the top (visible on every
  page load), file upload control, in-browser recording via
  `MediaRecorder` (webcam+mic, live preview, auto-uploads `.webm` on
  stop), clickable session list (filename, upload date, duration) with
  an HTML5 player for playback. Server errors (bad type, too large)
  surface as inline messages.
- `.gitignore` excludes `storage/recordings/*` and `storage/*.db` —
  recordings and personal data are never committed (verified via
  `git status` before commit).
- `tests/test_smoke.py` (pytest): homepage loads with disclaimer text,
  upload → appears in session list → streams back correctly, rejects
  unsupported file type, rejects empty file, missing recording id
  returns 404. **5/5 passing**, independently re-run and verified (the
  first self-reported pass from Claude Code CLI didn't actually
  reproduce — a missing `pytest.ini` for `pythonpath` was the cause;
  fixed and reconfirmed before committing).
- `README.md` — project overview, Phase 1 scope, install/run
  instructions, disclaimer restated in writing.
- `requirements.txt` — fastapi, uvicorn, python-multipart, pytest,
  httpx.

**Run it:**
```bash
cd ~/projects/interview-coach
.venv/bin/uvicorn main:app --reload
# open http://127.0.0.1:8000
```

**No paid APIs used in Phase 1** (nothing to analyze yet — pure
upload/store/list/playback).

---

## Phase 2 — Questions & answers analysis — NOT STARTED

Transcribe the audio, separate interviewer questions from the user's
answers, and generate a written review per question: what was asked,
what the user did well, what was weak/wrong, what they should have said
instead, and concretely how to improve.

**Planned approach (discussed with user, not yet built):**
- **Transcription:** local Whisper (free, runs on-device, no audio
  leaves the machine). Tradeoff flagged to user: slower than an API,
  and pulling in `torch`/`ffmpeg`-based dependencies is a heavier local
  install than Phase 1's dependencies.
- **Q&A segmentation + written analysis:** requires real LLM reasoning
  over the transcript (identifying question/answer boundaries, judging
  answer quality, drafting improved phrasing). No good free/local
  substitute for this reasoning step at usable quality — will use the
  Claude API directly for this step (text-only, so cost is small per
  session — pennies, not dollars, but not zero). **This paid-API use
  will be flagged to the user again at the start of Phase 2 before
  building, per the cost-tradeoff rule.**

---

## Phase 3 — Voice & tone analysis — NOT STARTED

Analyze speaking pace, filler words, long pauses, hesitation,
confidence, and energy. Explain what tone conveyed, where it helped or
hurt, and how to fix specific moments — with timestamps.

**Anticipated approach:** derive pace/pauses/filler-word counts from the
Phase 2 transcript + audio timing data (mostly free/local, using the
existing transcript's word-level timestamps if Whisper provides them,
plus basic signal analysis for pauses/energy). The interpretive
narrative ("what your tone conveyed and how to fix it") again needs LLM
reasoning — same paid-API tradeoff as Phase 2, to be re-flagged before
building.

---

## Phase 4 — Body language analysis — NOT STARTED

Analyze the video for facial expressions, hand gestures, and posture.
Point out specific moments (with timestamps) where a gesture or
expression was good or bad, and explain why it reads that way to an
interviewer.

**Approach — already discussed and approved by user:**
- **Hybrid approach approved:** MediaPipe (free, local) for raw
  facial-landmark / hand / pose detection frame-by-frame, rather than
  sending raw video frames to a vision-capable LLM repeatedly (which
  would be the most expensive option in the whole project — cost scales
  with video length). MediaPipe's structured landmark output is then
  handed to an LLM (paid API, text-only at that point, so cheap) to
  interpret the patterns into human-readable coaching feedback with
  timestamps.
- **Explicitly ruled out per user instruction:** frame-by-frame
  vision-LLM analysis of raw video. Do not silently switch back to this
  even if MediaPipe proves fiddly — surface any difficulty to the user
  instead.

---

## Phase 5 — Final review — NOT STARTED

Combine Phase 2–4 outputs into one structured, clean, readable report
per session: overall score/impression, top strengths, top 3 things to
fix, and a section-by-section breakdown — something the user would
actually review before a real interview.

**Anticipated approach:** primarily a synthesis/formatting step over
already-generated Phase 2–4 outputs (one more, larger LLM reasoning
call to combine them into the final structured report — paid API,
flagged before building, but should be the last remaining recurring
cost per session since raw transcription/landmark extraction stays
local/free).

---

## Standing decisions (apply to every remaining phase)

1. Local-only, single-user — no hosting/auth/multi-tenant work needed.
2. Local storage only — no cloud storage.
3. Default to free/local processing; paid APIs only where no viable
   local alternative exists, and flagged to the user before use each
   time a *new* paid API is introduced.
4. Body language: MediaPipe + LLM-interpretation hybrid — approved,
   frame-by-frame vision-LLM explicitly ruled out.
5. Clean, simple UI — vanilla HTML/CSS/JS, no framework.
6. Commit and push after every phase. Check in with the user before
   starting the next phase.
