# PhoneGuard Memes (v1.0.0)

**PhoneGuard Memes** is a local-first Windows 10/11 Python application (`Python 3.10+`) that watches a live camera feed for mobile phone usage and responds with fullscreen meme playback—complete with smart rarity drops, MediaPipe hand gesture controls, opt-in head-pose events, Pomodoro Focus Mode, achievements, reaction history/statistics, and an Arabic-first (RTL) / English (LTR) local web dashboard.

> All computer vision, meme storage, analytics, and the local web server (`http://127.0.0.1:8000`) stay strictly on your machine. No cloud upload, telemetry, or external backend is required.

---

## Project Structure

```text
.
├── .vscode/
│   └── launch.json                     # VS Code debug targets (Webcam, Video File, Dashboard Only, Check)
├── data/
│   ├── thumbnails/                     # Auto-generated meme thumbnails
│   └── .gitkeep
├── memes/
│   ├── jackpot/                        # Optional Legendary jackpot clips
│   └── .gitkeep
├── phoneguard/
│   ├── __init__.py
│   ├── achievements.py                 # Persistent achievement definitions, progress & dashboard toasts
│   ├── app.py                          # PhoneGuardApp lifecycle orchestrator & live config propagation
│   ├── camera.py                       # Threaded latest-frame camera capture (Webcam, RTSP/IP, Video)
│   ├── config.py                       # Typed YAML configuration dataclasses, validation & persistence
│   ├── database.py                     # SQLite WAL connection manager & domain repositories
│   ├── detector.py                     # YOLOv8 phone + person detection & pickup strategies
│   ├── event_bus.py                    # Thread-safe internal pub/sub EventBus
│   ├── focus.py                        # Pomodoro Focus / Break timer, suppression & interruptions
│   ├── gestures.py                     # Optional MediaPipe Hands controls (Stop, Skip, Mute, Like/Replay)
│   ├── head_pose.py                    # Explicitly opt-in MediaPipe FaceMesh + solvePnP events
│   ├── history_stats.py                # Event persistence, daily/weekly stats & CSV export
│   ├── library_service.py              # Meme library CRUD, hash dedup, security checks & directory watcher
│   ├── logging_setup.py                # Console + rotating file logging
│   ├── main.py                         # CLI entrypoint & overrides
│   ├── meme_engine.py                  # Rarity tiers, anti-repeat, pity timers, reels & Jackpot selection
│   ├── pipeline.py                     # Non-blocking single-flight vision worker & state coordinator
│   ├── playback_controller.py          # Connects detection/Focus/gestures/head-pose -> MemeEngine -> Player
│   ├── player.py                       # 64-bit VLC primary + OpenCV fallback fullscreen player (9:16 fit modes)
│   ├── state_machine.py                # IDLE -> DETECTING -> PLAYING -> COOLDOWN -> PAUSED
│   ├── utils.py                        # Source normalization & directory utilities
│   └── web/
│       ├── app.py                      # FastAPI + stdlib fallback HTTP server, Range (206) & UTF-8 uploads
│       ├── i18n.py                     # Arabic (RTL) & English (LTR) catalog
│       ├── templating.py               # Jinja2 + XSS-safe stdlib fallback renderer
│       ├── static/
│       │   ├── app.css
│       │   └── app.js
│       └── templates/
│           ├── base.html
│           ├── home.html
│           ├── library.html
│           ├── focus.html
│           ├── achievements.html
│           ├── history.html
│           └── settings.html
├── tests/                              # Unit & full-stack end-to-end tests
├── config.yaml                         # Default runtime configuration
├── requirements.txt                    # Python dependencies
└── README.md
```

---

## Windows 10/11 Setup

1. **Python 3.10+** (64-bit recommended).
2. **64-bit VLC Media Player** installed from videolan.org if using the primary `vlc` backend (matches 64-bit Python `python-vlc`; if unavailable, PhoneGuard automatically falls back to OpenCV `opencv` playback).
3. Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

- **CPU / CUDA GPU**: Runs on CPU by default (`detection.device: "auto"` uses CUDA automatically when `torch.cuda.is_available()` succeeds and falls back to CPU safely otherwise).

---

## Core Features

1. **Video Sources (`camera:`)**: Laptop/USB webcam index (`0`, `1`), DroidCam / IP Webcam / RTSP / HTTP MJPEG URLs, or local video files for repeatable testing, with backoff reconnection and latest-frame dropping.
2. **Phone Pickup Detection (`detection:`)**: Ultralytics YOLO COCO `cell phone` (class ID `67`) detection paired with person bounding-box heuristics (`hybrid`, `proximity`, `sustained`), consecutive-frame confirmation (`confirm_frames`), and `absence_timeout_sec`.
3. **Smart Meme Engine (`meme_engine:` & `playback:`)**:
   - **Rarity tiers**: Common (`60%`), Rare (`25%`), Epic (`12%`), Legendary (`3%`) with pity timers for Rare+/Epic+, streak prevention, recent-play penalty, cycle-before-repeat, Jackpot encounter banner, and optional 2–3 clip Reel sequences (`--reel`).
   - **Fullscreen Video Player**: Primary 64-bit `python-vlc` + `OpenCVFallbackBackend`, monitor selection (`monitor_index`), and vertical 9:16 fit modes (`blur_pad`, `contain`, `cover`).
4. **Hand Gesture Controls (`gestures:`)**: Optional MediaPipe Hands (`OPEN_PALM` hold = Stop, `PEACE_SIGN` = Skip, `FIST` = Mute toggle, `THUMBS_UP` = Like/Replay) with hold/stability/release latching.
5. **Opt-In Head Pose (`head_pose:`)**: Strictly off unless both `enabled: true` and `explicit_opt_in: true` (or `--enable-head-pose`). Publishes sustained gaze/pose events with optional meme tag filter & rarity boost.
6. **Local Web Dashboard (`http://127.0.0.1:8000`)**:
   - **Home / Live**: Camera preview, detection overlays toggle, privacy blur toggle, live FPS/state/playback status, and Start/Pause/Stop/Skip/Mute controls.
   - **Library**: Drag-and-drop multi-file upload (UTF-8 Arabic filename safe), automatic duplicate SHA-256 detection, HTTP `206` seeking preview modal, thumbnails, inline edits, bulk actions, auto-rarity assignment, and live `./memes` directory watcher.
   - **Focus Mode**: Pomodoro rounds, hotkey `Ctrl+Shift+F`, configurable phone suppression/interruption behavior, and break allowances.
   - **Achievements & History**: Persistent badges, live toasts, searchable/filterable table & timeline, 7-day & rarity bar stats, CSV export (UTF-8 BOM for Excel), and confirmation-guarded clear.
   - **Settings**: Live reload across vision, playback, meme engine, head pose, privacy, and Arabic (`RTL`) / English (`LTR`) UI language.

---

## Running & CLI Flags

```powershell
# Full application (Vision + Playback + Local Web Dashboard on http://127.0.0.1:8000)
python -m phoneguard.main --config config.yaml

# Dashboard only (manage meme library, Focus Mode, history & settings without opening webcam)
python -m phoneguard.main --config config.yaml --dashboard-only

# Test with a prerecorded video file on CPU
python -m phoneguard.main --config config.yaml --source test_phone.mp4 --device cpu --log-level DEBUG

# Enable opt-in head pose and reel mode
python -m phoneguard.main --config config.yaml --enable-head-pose --reel

# Foundation sanity check and exit
python -m phoneguard.main --config config.yaml --check-only
```

---

## Running Tests

```powershell
python -m unittest discover -s tests -v
# or
pytest -v
```

---

## Known Limitations

- `OpenCVFallbackBackend` renders video frames (with vertical `blur_pad`/`contain`/`cover` framing), while full audio output relies on 64-bit `VLC` (`python-vlc` + desktop VLC installation).
- Real webcam/RTSP capture, CUDA GPU inference, live YOLOv8 weights (`yolov8n.pt` download on first run), and MediaPipe Hands/FaceMesh detection require desktop hardware and the packages in `requirements.txt`.
