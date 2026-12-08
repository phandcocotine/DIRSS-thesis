# Disciplinary Review Support

A Windows application for capturing and reviewing interviews on the local machine. Staff can manage cases and sessions, review recordings and timestamped events, and export reports. Use the underlying recording and context when reviewing any model output.

## Project layout

| Folder | What to work on |
| --- | --- |
| `frontend/` | React screens, device capture, review playback, and the API client |
| `backend/` | FastAPI routes, local data, inference, transcription, and reports |
| `ml/` | Audio and facial feature extraction, training, and shared model code |
| `desktop/` | Electron launcher and Windows application resources |
| `packaging/windows/` | PyInstaller and Electron build workflow |
| `tools/` | Backend launcher, offline model preparation, and targeted checks |

## Start developing on Windows

Use 64-bit Python 3.11, Node.js 22 or later, and npm. Dependency installation and optional model preparation can use a connected machine. The running app uses localhost and local model files.

From the project root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
npm --prefix frontend ci
Copy-Item .env.example .env
$env:SECRET_KEY = [guid]::NewGuid().ToString('N')
powershell -ExecutionPolicy Bypass -File .\tools\run_backend.ps1
```

If pip builds `llama-cpp-python` from source, install Visual Studio Build Tools with the C++ workload and CMake. The launcher also accepts `-PythonExe` for an existing environment.

In another terminal, run `npm --prefix frontend run dev` and open `http://127.0.0.1:5173`. Check the backend at `http://127.0.0.1:8000/health`. First startup creates a local SQLite database and seeds a development administrator. The initial local username is `admin` and the initial password is `Admin1234`. Change the password on first sign-in.

The template points to `runtime/app.db`. Keep `.env` for local overrides and set `SECRET_KEY` there to reuse it across terminals. Keep real case data, credentials, recordings, and exports in local storage.

## Offline resources and desktop builds

The local `dirss` copy already has the offline runtime resources. For a fresh clone, download `audio_best_model.pth` and `facial_optimized_rf_model.pkl` from the [DIRSS trained-model release](https://github.com/phandcocotine/DIRSS-thesis/releases/tag/v0.1.0). Put them in the first two paths below. Copy the remaining offline resources and FFmpeg from a prepared local copy or use the preparation instructions below.

| Path | Resource |
| --- | --- |
| `ml/audio/models/audio_best_model.pth` | Deployed vocal CNN |
| `ml/facial/models/facial_optimized_rf_model.pkl` | Deployed facial Random Forest |
| `backend/models/faster-whisper-medium/` | CTranslate2 Whisper Medium model and tokenizer files |
| `backend/models/Qwen3-ASR-0.6B/` | Optional local transcription fallback for development, included in desktop builds |
| `backend/models/qwen2.5-1.5b-instruct-q4_k_m.gguf` | Local report-writing model |
| `pretrained_models/spkrec-ecapa-voxceleb/` | Speaker-matching weights and configuration |
| `backend/bin/ffmpeg.exe` | Local media processing |

On a connected preparation machine, `python tools/download_whisper_model.py` fetches the default Whisper files. Use `python tools/download_qwen_asr.py --destination backend/models/Qwen3-ASR-0.6B` to prepare the Qwen fallback. Keep the model files together.

Build the unpacked Windows desktop app from the root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
powershell -ExecutionPolicy Bypass -File .\packaging\windows\package_desktop.ps1
```

The output goes to `desktop/dist/win-unpacked/`. Once the Python environment and both npm dependency trees are prepared, pass `-SkipNpmInstall` to reuse them for an offline rebuild.

## Train candidate models

Use locally obtained CREMA-D, TESS, and CASME II data. The examples write to the ignored `training-output/` directory. Run them from the root with the project environment activated.

```powershell
. .\.venv\Scripts\Activate.ps1

python -m ml.audio.train_combined_audio_experiment --cremad-root 'C:/Datasets/CREMA-D/AudioWAV' --tess-root 'C:/Datasets/TESS' --output training-output/audio/evaluation.json --combined-model-output training-output/audio/combined.pth --tess-model-output training-output/audio/tess.pth --best-model-output training-output/audio/best-candidate.pth --split-metadata-output training-output/audio/splits.json --prediction-records-output training-output/audio/predictions.json

python -m ml.facial.extract_casme2_objective_motion_features --dataset-root 'C:/Datasets/CASME2' --output training-output/facial/features.csv --log-file training-output/facial/extraction.log
python -m ml.facial.train_optimized_facial_rf --features training-output/facial/features.csv --output-dir training-output/facial
```

For CASME II, use the `Cropped/` layout and the annotation and objective-class spreadsheets. Use `--help` for explicit spreadsheet paths and training options. Evaluate candidates with held-out data and the live runtime before replacing any deployed checkpoint. Keep the previous model and its settings available for rollback.

## Check your changes

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m compileall backend/app ml
$env:PYTHONPATH = (Resolve-Path backend).Path
$env:DATABASE_URL = 'sqlite:///./runtime/test-app.db'
$env:SECRET_KEY = [guid]::NewGuid().ToString('N')
.\.venv\Scripts\python.exe -m pytest backend/tests
.\.venv\Scripts\python.exe tools/test_annotation_review.py
.\.venv\Scripts\python.exe tools/test_transcription_warmup.py
npm --prefix frontend run build
node --test frontend/src/utils/landmarkPreview.test.js desktop/backend-startup.test.cjs
```

Use a fresh local database and synthetic media for smoke tests. Check consent, capture, replay, and report export when changing those workflows. Keep facial and vocal event inference in the backend and keep reviewer-facing language neutral. Validate changes to thresholds, fusion, event formats, and persistent storage before shipping.
