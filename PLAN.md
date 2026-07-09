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

## Phase 2 — Questions & answers analysis — ✅ DONE (committed & pushed)

**Repo:** https://github.com/kareemfawaz04-cmd/interview-coach
**Commit:** `ec8ddc0` — "Phase 2: local Whisper transcription + Claude API Q&A analysis"

Transcribe the audio, separate interviewer questions from the user's
answers, and generate a written review per question: what was asked,
what the user did well, what was weak/wrong, what they should have said
instead, and concretely how to improve.

Built:
- **Transcription:** local `faster-whisper` (free, on-device). Chosen
  over openai-whisper — prebuilt CTranslate2 wheels, no torch
  dependency, bundles its own ffmpeg decoder via PyAV, installs more
  reliably. Model lazy-loaded and cached on first use so server startup
  stays fast.
- **Q&A segmentation + written analysis:** Claude API (text-only,
  pennies per session) — the paid-API use flagged to and approved by
  the user before building, per the cost-tradeoff rule. Segments
  interviewer questions from answers and writes a per-question review:
  what was asked, what went well, weaknesses, what a stronger answer
  would have said, and concrete improvement tips.
- `POST /api/sessions/{id}/analyze` — runs transcription + analysis,
  stores result in a new `analyses` table (added to the existing
  SQLite DB via `CREATE TABLE IF NOT EXISTS`, so Phase 1 DBs upgrade in
  place) keyed to the session id. Re-analyzing replaces the stored
  result.
- `GET /api/sessions/{id}/analysis` — fetch stored analysis, 404 if
  none exists yet.
- Missing `ANTHROPIC_API_KEY` returns a clear, descriptive 500 *before*
  transcription starts (no wasted transcription time), not a silent
  crash. Transcription failures and empty transcripts also surface as
  clear errors (500 / 422) rather than failing silently.
- Frontend: each session now has an **Analyze** button — shows a
  loading state while processing, then renders per-question review
  cards inline.
- `tests/test_analysis.py` (pytest): 8 new tests, whisper transcription
  and the Claude API call both monkeypatched/mocked so tests run fast
  with no real audio, model download, or API key needed. Covers
  analyze → fetch, re-analyze replaces stored result, missing session
  404, missing analysis 404, missing API key 500, transcription
  failure 500, empty transcript 422, markdown-fenced JSON parsing.
  **13/13 total tests passing** (5 Phase 1 + 8 Phase 2) — independently
  re-run by the user's agent (not just the build tool's self-report):
  ran pytest directly, booted the live server, hit `/api/upload` and
  `/api/sessions/{id}/analyze` for real, and confirmed the
  missing-API-key path returns the expected clean 500.

**Run it (now requires `ANTHROPIC_API_KEY` for the analyze step):**
```bash
cd ~/projects/interview-coach
export ANTHROPIC_API_KEY=sk-...
.venv/bin/uvicorn main:app --reload
# open http://127.0.0.1:8000
```

---

## Phase 3 — Voice & tone analysis — ✅ DONE (committed & pushed)

**Repo:** https://github.com/kareemfawaz04-cmd/interview-coach
**Commit:** `5793b63` — "Phase 3: voice & tone analysis (pace, pauses, fillers, energy + Claude narrative)"

Analyze speaking pace, filler words, long pauses, hesitation,
confidence, and energy. Explain what tone conveyed, where it helped or
hurt, and how to fix specific moments — with timestamps.

Built:
- **Word-level timestamps:** `transcribe_with_word_timestamps()` reuses
  the same cached faster-whisper model as Phase 2
  (`word_timestamps=True`), via a shared model-loading helper. Phase
  2's original `transcribe_recording()` path is unchanged — same
  behavior as before.
- **Local/free signal processing** (no new heavy dependency — audio is
  decoded via faster-whisper's bundled PyAV, no librosa/soundfile
  needed): speaking pace (WPM overall + per pause-delimited chunk as a
  per-answer proxy), long pauses (>1.5s, with timestamps), filler word
  counts/rate/timestamps (um, uh, like, you know, sort of, kind of, i
  mean, basically, etc — phrases not double-counted), RMS energy
  variation over 0.5s windows (mean, variation coefficient,
  quietest/loudest moments, capped timeline).
- **Interpretive narrative:** `analyze_voice_metrics()` sends only the
  computed metrics (never raw audio) to the Claude API — same
  paid-API pattern as Phase 2, text-only, cheap, flagged to and
  approved by the user before building. Produces a narrative on what
  the patterns conveyed (confidence/hesitation/energy), specific
  timestamped moments that helped or hurt, and concrete fixes.
- `POST /api/sessions/{id}/analyze-voice` / `GET
  /api/sessions/{id}/voice-analysis` — new `voice_analyses` table
  (`CREATE TABLE IF NOT EXISTS`, existing DBs upgrade in place). Same
  error-handling pattern as Phase 2: 404 missing session, clear 500 if
  `ANTHROPIC_API_KEY` unset, 500 on transcription/decode/API failure.
- Frontend: "Analyze Voice & Tone" button per session alongside the
  Phase 2 "Analyze" button, loading state, renders narrative + key
  metrics + timestamped moments inline.
- `tests/test_voice.py`: 12 new pytest tests (whisper, signal
  processing, and Claude API all mocked/monkeypatched).
  **25/25 total tests passing** (5 Phase 1 + 8 Phase 2 + 12 Phase 3) —
  independently re-verified: ran pytest myself, booted the live
  server, hit `/api/upload` and `/api/sessions/{id}/analyze-voice` for
  real, confirmed the missing-API-key path returns the expected clean
  500.

**Note:** built via a resumed Claude Code CLI session after it hit a
Pro-plan session-usage limit mid-Phase-3 (partial `main.py`/frontend
edits were left in the working tree, uncommitted); resumed with
`--resume <session-id>` using purchased API credits to finish cleanly
rather than restarting from scratch.

---

## Phase 4 — Body language analysis — ✅ DONE (committed & pushed)

**Repo:** https://github.com/kareemfawaz04-cmd/interview-coach
**Commit:** `afe39b1` — "Phase 4: body language analysis (MediaPipe landmarks + Claude narrative)"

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

Built:
- `extract_body_landmarks()` samples video at 1fps and runs MediaPipe's
  `HolisticLandmarker` (face mesh + hands + pose) locally via
  PyAV-decoded frames. Only numeric geometry ever leaves the function
  (smile score, mouth open/width, brow raise, wrist positions,
  nose/shoulder positions) — raw frames/pixels are never sent anywhere,
  matching the approved hybrid approach.
- `compute_body_metrics()` — pure local math aggregating into ≤120
  windows of ≥5s (same cap pattern as Phase 3's energy timeline):
  expression label, gesture activity (wrist speed), hands-visible %,
  shoulder tilt, head-drop (slouch proxy), sway, overall
  summaries/detection rates.
- `analyze_body_metrics()` sends only the structured JSON summary
  (never video/images) to Claude for the narrative + timestamped
  helped/hurt moments — the system prompt explicitly states it's
  receiving landmark-derived numbers, not images.
- `POST /api/sessions/{id}/analyze-body` / `GET
  /api/sessions/{id}/body-analysis` — new `body_analyses` table
  (`CREATE TABLE IF NOT EXISTS`). Same error pattern as Phases 2/3: 404
  missing session, clear 500 if `ANTHROPIC_API_KEY` unset, plus new
  422s for audio-only sessions and no-person-detected videos.
- Frontend: third "Analyze Body Language" button per session, loading
  state, narrative + key stats + timestamped moments inline.
- `tests/test_body.py`: 14 new pytest tests (MediaPipe + Claude API
  mocked, no real video/model download needed for tests).
  **39/39 total tests passing** (5 Phase 1 + 8 Phase 2 + 12 Phase 3 +
  14 Phase 4).

**Important finding from independent verification (beyond the mocked
test suite):** MediaPipe's `HolisticLandmarker` actually **failed at
runtime** on this machine with `OSError: libGLESv2.so.2: cannot open
shared object file` — a missing system graphics library that the
mocked pytest suite could not catch (it never exercises real
MediaPipe). Fixed by installing the `libgles2` system package (`sudo
apt install libgles2`) — this is now noted as a system prerequisite in
`requirements.txt` and `README.md`. Re-confirmed after the fix: booted
the live server for real, uploaded an actual ffmpeg-generated test
video, hit `/analyze-body` with no API key (clean 500, fails fast
before any processing) and then with a fake-but-present key to force
execution of the real un-mocked MediaPipe pipeline — got the expected
"No person could be detected" 422 (test video has no person in it),
proving decode → frame sampling → `HolisticLandmarker` → aggregation
genuinely work end-to-end on this machine, not just in mocked tests.

**System prerequisite (Linux):** `sudo apt install libgles2` is
required for MediaPipe to function — document this for anyone else
setting up the project.

---

## Phase 5 — Final review — ✅ DONE (committed & pushed) — 🎉 PROJECT COMPLETE

**Repo:** https://github.com/kareemfawaz04-cmd/interview-coach
**Commit:** `1708ca4` — "Phase 5 (final): combined report synthesizing Q&A, voice, and body analyses"

Combine Phase 2–4 outputs into one structured, clean, readable report
per session: overall score/impression, top strengths, top 3 things to
fix, and a section-by-section breakdown — something the user would
actually review before a real interview.

Built:
- `POST /api/sessions/{id}/final-report` — requires the Q&A, voice/tone,
  and body language analyses to already exist for the session; returns
  a clear 409 listing exactly which are missing rather than
  auto-triggering them (user must run each analysis step first). Sends
  only the three already-generated text/JSON results (never raw
  audio/video) to Claude for one synthesis call producing:
  `overall_score` (1–10), `overall_impression`, `strengths`,
  `top_fixes` (exactly 3, each with fix/why/how), and a per-section
  (qa/voice/body) headline + review. The prompt asks Claude to
  cross-reference the three analyses (e.g. hesitant answers + long
  pauses + closed posture reinforcing each other). Stored via `INSERT
  OR REPLACE` in a new `final_reports` table — regenerating replaces
  it.
- `GET /api/sessions/{id}/final-report` — fetch stored report, 404 if
  none.
- Same `ANTHROPIC_API_KEY` missing → clear 500 pattern as Phases 2–4.
- Frontend: a visually distinct "★ Final Report" button (purple
  gradient) after the three analysis buttons, with a tooltip on
  prerequisites. Renders the overall score/impression prominently,
  strengths, top 3 fixes, and section-by-section breakdown — this is
  the capstone/main deliverable of the app.
- `tests/test_final.py`: 14 new pytest tests — all 7 combinations of
  missing prerequisites (tested against real stored rows via the
  actual Phase 2–4 endpoints, not faked DB state), successful
  synthesis (verified it actually receives the stored analysis data),
  regeneration replaces stored report, missing API key, synthesis
  failure, fetch-missing 404.
  **53/53 total tests passing** (5 Phase 1 + 8 Phase 2 + 12 Phase 3 +
  14 Phase 4 + 14 Phase 5) — independently re-verified: ran pytest
  myself, booted the live server, uploaded a real test file, hit
  `/final-report` with zero prerequisites run and confirmed the exact
  expected 409 listing all three missing analyses by name, with no
  auto-triggering and no crash.

---

## 🎉 Project status: all 5 phases complete

All phases built, independently verified (not just trusting Claude
Code CLI's self-reports — every phase had its tests re-run personally
and its live endpoints hit for real), committed, and pushed. The app
now takes an uploaded/recorded interview video all the way through to
a single combined coaching report: transcription → Q&A review →
voice/tone review → body language review → synthesized final report.

**Full run instructions:**
```bash
cd ~/projects/interview-coach
export ANTHROPIC_API_KEY=sk-...
.venv/bin/uvicorn main:app --reload
# open http://127.0.0.1:8000
```

**System prerequisites (Linux):** `sudo apt install libgles2` (required
for MediaPipe body-language landmark detection to function — this was
caught by independent verification, not the mocked test suite, in
Phase 4).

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
