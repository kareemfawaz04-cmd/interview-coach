# Interview Coach

A local-only, single-user web app for practicing and reviewing interviews.
Upload or record an interview, then get an AI coaching review of what was
asked and how you answered (Q&A), how you sounded (voice & tone), how you
looked (body language) — and one combined final report with an overall score,
your top strengths, and the top 3 things to fix before the real interview.

The project was built in five phases and is now **complete**: this repository
implements **all 5 phases**, plus optional **speaker diarization** ("who said
what", see below). All heavy processing (transcription, voice signal
analysis, body landmark extraction, speaker diarization) runs locally and
free; only the written coaching feedback uses the Anthropic Claude API, and
only text/metrics are ever sent — never your audio, video, or images.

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

## Phase 3 — voice & tone analysis ✅ done

- **All signal processing is local and free** — no new paid API. The same
  local faster-whisper model is run with `word_timestamps=True` to get
  per-word start/end times, and the audio is decoded to raw samples with
  faster-whisper's bundled PyAV decoder (no system ffmpeg, no
  librosa/soundfile — just numpy). From that, the app computes:
  - **Speaking pace** — words per minute, overall and per pause-delimited
    stretch of speech (a good local proxy for per-answer pace).
  - **Long pauses** — gaps between words longer than 1.5 s, with timestamps.
  - **Filler words** — keyword matching for *um, uh, erm, hmm, like,
    basically, literally, actually, you know, sort of, kind of, i mean*, …
    with counts, rate per minute, and timestamps.
  - **Energy/volume variation** — RMS loudness over 0.5 s windows (mean,
    variation, quietest/loudest moments, bounded timeline).
- **The interpretive narrative uses the Anthropic Claude API** — only the
  computed metrics are sent (never audio). Claude writes what the pace,
  pauses, fillers, and energy patterns likely conveyed (confidence,
  hesitation, energy), flags specific timestamped moments that helped or
  hurt, and gives concrete fixes.
- Each session has an **Analyze Voice & Tone** button next to Analyze, with a
  loading state; results (key metrics, narrative, timestamped moments, pause
  list) render inline and are stored in a new `voice_analyses` SQLite table
  (existing DBs upgrade in place).

### Endpoints (Phase 3)

- `POST /api/sessions/{id}/analyze-voice` — transcribe with word timestamps,
  compute the voice metrics locally, run the Claude narrative step, store and
  return the result (`{session_id, created_at, metrics, narrative, moments}`).
- `GET /api/sessions/{id}/voice-analysis` — return the stored voice analysis
  (404 if not yet analyzed).

No new environment variables. `ANTHROPIC_API_KEY` (already required since
Phase 2) is also required for the voice narrative step — without it,
`POST …/analyze-voice` returns the same kind of clear 500 error before any
transcription work is done.

## Phase 4 — body language analysis ✅ done

- **Landmark extraction is local and free** — raw video frames are **never
  sent to any LLM or vision API** (explicitly ruled out; only numeric
  landmark-derived signals leave the machine). Video frames are decoded with
  faster-whisper's bundled PyAV and sampled sparsely (1 fps), then run through
  [MediaPipe](https://developers.google.com/mediapipe) holistic landmarking
  (face mesh + hands + pose). The holistic `.task` model (~14 MB) is
  downloaded automatically on first body analysis and cached under
  `~/.cache/interview-coach/`; override the location with
  `INTERVIEW_COACH_MP_MODEL`.
- From the landmark geometry the app computes, per 5-second window (timeline
  capped at 120 points, like Phase 3's energy timeline) plus overall:
  - **Facial expression proxies** — mouth-corner lift relative to face height
    (smiling / neutral / frowning), mouth openness/width, eyebrow raise.
  - **Gesture activity** — wrist movement speed between sampled frames
    (normalized image units per second) and how often hands are in frame.
  - **Posture** — shoulder-line tilt from level, head height relative to the
    shoulder midpoint (slouch / looking-down proxy), and side-to-side sway of
    the shoulder midpoint (fidgeting proxy), plus face/pose visibility rates.
- **The interpretive narrative uses the Anthropic Claude API** — only the
  computed landmark summary is sent (never video, frames, or images). Claude
  writes what the expressions, gestures, and posture likely conveyed to an
  interviewer, flags timestamped moments that helped or hurt and why they
  read that way, and gives concrete fixes.
- Each session has an **Analyze Body Language** button next to the other two,
  with a loading state; results (key stats, narrative, timestamped moments)
  render inline and are stored in a new `body_analyses` SQLite table
  (existing DBs upgrade in place).
- Audio-only sessions (`.mp3`, `.wav`, `.m4a`) return a clear 422 — there is
  no video to analyze. Videos where no person is ever detected also return a
  422 instead of a meaningless review.
- On Linux, mediapipe needs the system GLES library. If body analysis fails
  with `libGLESv2.so.2: cannot open shared object file`, install it with:
  `sudo apt install libgles2`

### Endpoints (Phase 4)

- `POST /api/sessions/{id}/analyze-body` — sample video frames, extract
  MediaPipe landmarks locally, compute the windowed body-language summary, run
  the Claude narrative step, store and return the result
  (`{session_id, created_at, metrics, narrative, moments}`).
- `GET /api/sessions/{id}/body-analysis` — return the stored body language
  analysis (404 if not yet analyzed).

New (optional) environment variable: `INTERVIEW_COACH_MP_MODEL` — path where
the MediaPipe holistic model is cached (default
`~/.cache/interview-coach/holistic_landmarker.task`). `ANTHROPIC_API_KEY`
(already required since Phase 2) is also required for the body language
narrative — without it, `POST …/analyze-body` returns the same kind of clear
500 error before any landmark extraction work is done.

## Phase 5 — combined final report ✅ done

- **The capstone feature**: one structured report per session that combines
  the three earlier analyses into what you'd actually read the night before a
  real interview — an overall score (1–10) and impression, your top
  strengths, the **top 3 things to fix** (each with why it's costing you and
  how to work on it), and a section-by-section breakdown (Q&A, voice & tone,
  body language).
- **Pure synthesis — nothing is reprocessed.** The already-stored Phase 2–4
  results (per-question review, voice narrative + key metrics, body language
  narrative + key metrics) are sent to the Anthropic Claude API in one call;
  raw audio/video never enters this step and no transcription or landmark
  extraction is re-run.
- **All three analyses must exist first.** The report deliberately does *not*
  auto-trigger the earlier steps (each is slow and the narrative steps are
  paid) — if any are missing, the endpoint returns a 409 listing exactly
  which analyses still need to be run.
- Each session has a prominent **★ Final Report** button after the three
  analysis buttons, with a loading state; the report renders inline (score
  badge, impression, strengths, top-3 fixes, section cards) and is stored in
  a new `final_reports` SQLite table (existing DBs upgrade in place).
  Regenerating replaces the stored report.

### Endpoints (Phase 5)

- `POST /api/sessions/{id}/final-report` — synthesize the stored Q&A, voice,
  and body language analyses into the combined report, store and return it
  (`{session_id, created_at, report: {overall_score, overall_impression,
  strengths, top_fixes, sections}}`). Returns 409 (with the missing steps
  listed) if any of the three analyses haven't been run yet.
- `GET /api/sessions/{id}/final-report` — return the stored final report
  (404 if not yet generated).

No new environment variables and no new dependencies. `ANTHROPIC_API_KEY`
(required since Phase 2) is also required for the synthesis — without it,
`POST …/final-report` returns the same kind of clear 500 error.

## Speaker diarization — "who said what" (post-Phase 5)

- **Diarization is local** and runs automatically as part of the Q&A analysis
  (`POST …/analyze`) when configured:
  [pyannote.audio](https://github.com/pyannote/pyannote-audio)'s
  `speaker-diarization-3.1` pipeline labels who spoke when, and those speaker
  segments are merged with the Whisper word timestamps into **speaker turns**
  (each word joins the segment containing its midpoint, or the nearest one;
  consecutive same-speaker words become one turn).
- Speakers get friendly sequential names — **Speaker 1, Speaker 2, …** in
  order of first appearance (not pyannote's arbitrary `SPEAKER_00` ids) —
  and a per-session rename mapping (see the speaker-labels endpoint below)
  lets you swap in real names later without touching the stored turns.
- **The Q&A review gets better**: when diarization succeeds, Claude receives
  the speaker-labeled dialogue (`Speaker 1: … / Speaker 2: …`) instead of
  the flat transcript, so interviewer questions vs. candidate answers are
  attributed correctly even across many back-and-forth exchanges.
- **Diarization is an enhancement, never a requirement.** If `HF_TOKEN` is
  missing, pyannote isn't installed, or the pipeline fails for any reason,
  the analysis silently falls back to the flat-transcript behavior (the
  analyze response reports the reason in `diarization_error`). Nothing
  crashes.
- The frontend's Q&A panel shows the turn-by-turn "who said what" transcript
  (**Show full transcript (by speaker)**) when available. A full in-UI rename
  flow is future work; the API for it already exists.

### HF_TOKEN required for diarization

`pyannote/speaker-diarization-3.1` (and its `segmentation-3.0` dependency)
are **gated** Hugging Face models: create a token at
<https://huggingface.co/settings/tokens> and accept both models' terms, then
put the token in a `.env` file in the project root (loaded automatically at
startup; a plain exported env var works too):

```bash
echo 'HF_TOKEN=hf_...' > .env
```

The model weights are downloaded once on first use and cached by Hugging
Face. Like the analyses, audio never leaves your machine — the token is only
used to download the model.

> **Dependency weight warning** — like the whisper/torch tradeoff flagged in
> Phase 2: `pyannote.audio` pulls in **torch and torchaudio** (several GB
> with CUDA libraries on Linux). It's listed in `requirements.txt`, but the
> app runs fine without it installed — you just don't get speaker labels.

### Endpoints (diarization)

- `GET /api/sessions/{id}/transcript` — the speaker-labeled transcript:
  `{session_id, created_at, diarized: true, turns: [{speaker, start, end,
  text}], speaker_labels: {"Speaker 1": "Speaker 1", ...}}`. If diarization
  didn't run for the latest analysis, returns `{diarized: false, transcript}`
  (the flat text). 404 if the session was never analyzed.
- `POST /api/sessions/{id}/speaker-labels` — rename speakers with a partial
  mapping, e.g. `{"Speaker 1": "Interviewer"}`; unmentioned speakers keep
  their names. Returns the full updated mapping. 400 on unknown speakers or
  empty names, 404 if there is no speaker-labeled transcript.
- `POST /api/sessions/{id}/analyze` (existing) now also returns
  `speaker_turns`, `speaker_labels`, and `diarization_error` alongside the
  transcript and questions, and refreshes the stored speaker transcript on
  every run.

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
tests/conftest.py       Keeps the real .env/HF_TOKEN out of all tests
tests/test_smoke.py     Phase 1 smoke tests
tests/test_analysis.py  Phase 2 analysis endpoint tests (whisper/Claude stubbed)
tests/test_voice.py     Phase 3 voice analysis tests (whisper/audio/Claude stubbed)
tests/test_body.py      Phase 4 body language tests (MediaPipe/Claude stubbed)
tests/test_final.py     Phase 5 final report tests (all analysis steps stubbed)
tests/test_diarization.py  Speaker diarization tests (pyannote/whisper/Claude stubbed)
```
