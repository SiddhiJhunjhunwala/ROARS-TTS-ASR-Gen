# ROARS TTS → ASR Evaluation

Runs ASR models on TTS re-synthesized ROARS child-response audio, scores the
transcripts against the human transcripts (WER / CER), and writes everything to
a Google Sheet. Runs on a Mac/Linux machine or on NCSA Delta (GPU); no Colab
needed.

## What's in here

| File | What it does |
|---|---|
| `roars_local_config.py` | Shared settings: Drive/audio root, Google service-account key, spreadsheet URL, path mapping |
| `extend_roars_data_local.py` | Builds a one-row-per-audio-file tab (e.g. `Qwen3TTS_Regen_v0`) from the `Raw Dataset` tab and an audio folder |
| `roars_asr_local.py` | Runs ASR (`context`, `noprompt`, `shortprompt`, `whisper`) on a tab and writes outputs, per-row metrics and a run summary |
| `add_external_asr.py` | Adds transcripts from external ASR JSONL files (fine-tuned Parakeet / Qwen3-ASR) as columns in the tab |
| `build_final_deliverable.py` | Builds the `Final_*` tabs: all TTS models, v0 only, old Qwen replaced by the regenerated Qwen, with recomputed WER/CER |
| `whisper_job.sh` | Slurm job script for running Whisper on a Delta GPU |

### Sheet tabs

- **Inputs:** `Raw Dataset` (one row per question), `LLM_Fixed_Transcripts` (older runs, all TTS models)
- **Built here:** `Qwen3TTS_Regen_v0` (one row per regenerated Qwen v0 file; ASR outputs are added as columns)
- **Results:** `Model_Outputs` and `Row_Metrics` (hidden), `Run_Summary`
- **Deliverable:** `Final_ASR_Outputs`, `Final_Row_Metrics`, `Final_Run_Summary`, `Final_Notes`

---

## Setup

### 1. Python environment

Use a clean conda env. Building on conda `base` can crash Whisper with an OpenMP error.

```bash
conda create -n roars python=3.11 ffmpeg -c conda-forge -y
conda activate roars
pip install openai-whisper gspread pandas jiwer openai whisper-normalizer
```

### 2. Google Sheets access (service account)

1. In Google Cloud Console, create a project and enable the **Google Sheets API** and **Google Drive API**.
2. Go to IAM & Admin → Service Accounts → Create, then Keys → Add key → JSON, and download the file.
3. Share the spreadsheet with the key's `client_email` as **Editor**.
4. Keep the key out of git (it's in `.gitignore`).

Check that it works:
```bash
python -c "from roars_local_config import *; print(get_gspread_client().open_by_url(SPREADSHEET_URL).title)"
```

### 3. Config

Edit `roars_local_config.py`:

```python
DRIVE_ROOT = Path("/Users/<you>/gdrive_mirror")          # any existing folder; logs go under it
SERVICE_ACCOUNT_JSON = "/Users/<you>/keys/credentials.json"
SPREADSHEET_URL = "https://docs.google.com/spreadsheets/d/<id>/edit"
```

The sheet stores absolute audio paths. When you run on a different machine,
map the saved prefix to the local one:
```bash
export ROARS_PATH_MAP="/Users/<you>/Downloads=$HOME/roars"
```

### 4. API server (GPT-4o runs only)

```bash
export OPENAI_BASE_URL="http://172.22.224.17:4000"   # lab LiteLLM proxy (VPN / lab network only)
export OPENAI_API_KEY="<lab key>"
```
The proxy must serve `gpt-4o-transcribe`. To test it:
```bash
f=$(ls /path/to/audio/*.wav | head -1)
curl -s -m 30 "$OPENAI_BASE_URL/v1/audio/transcriptions" \
  -H "Authorization: Bearer $OPENAI_API_KEY" -F model=gpt-4o-transcribe -F file=@"$f"
```

---

## Run

### 1. Build the per-file tab

In `extend_roars_data_local.py`, set the audio folder and version:
```python
TTS_PARENT_DIR = Path("/Users/<you>/Downloads")
TTS_MODELS = {"audio_qwen3tts_roars_xvec_full": "qwen3tts_regen"}   # {folder: label}
VERSIONS = [0]
```
Filenames must look like `roars_<student>_s<story>_Q<q>_v<version>.wav`.

```bash
python extend_roars_data_local.py
```
It should report how many files matched. Rows with no audio file are kept and marked `audio not found`.

### 2. ASR runs

```bash
# quick check first: no API calls, no writes
python roars_asr_local.py --runs context --dry-run --max-rows 5

# GPT-4o via the API proxy (no GPU needed)
python roars_asr_local.py --runs context noprompt

# Whisper large-v3 (use a GPU, see Delta below)
python roars_asr_local.py --runs whisper
```

- Each run prints a stamp. To resume an interrupted run, use the same stamp; rows already in `Model_Outputs` are skipped:
  ```bash
  python roars_asr_local.py --runs whisper --stamp 20261203_223502
  ```
- Outputs are saved every 50 rows.
- If the proxy returns rate-limit errors, lower `max_concurrent_openai_requests` (e.g. 10 → 2) in `make_run_configs()`.

### 3. External ASR (fine-tuned models)

Put the JSONL files next to the scripts (names are set in `SOURCES`), then:
```bash
python add_external_asr.py
```
Only the versions in `VERSIONS` (default v0) are used. Records are matched to rows by audio filename.

### 4. Build the deliverable

```bash
python build_final_deliverable.py
```
This builds the `Final_*` tabs and doesn't modify any other tab. It:
- keeps v0 only
- drops the old `qwen3tts` rows and adds `qwen3tts_regen`
- uses Whisper, GPT-4o Context, GPT-4o No Prompt and the fine-tuned columns

In `Final_Run_Summary`, a method/TTS/version row only appears when transcripts cover at least 95% of the files with audio. `ALL_MODELS` only appears when the method is available for every TTS model.

---

## Delta (NCSA) GPU run for Whisper

```bash
# from the Mac: copy scripts, key and audio (one Duo prompt)
rsync -av roars_local_config.py roars_asr_local.py whisper_job.sh credentials.json \
  ~/Downloads/audio_qwen3tts_roars_xvec_full <user>@login.delta.ncsa.illinois.edu:~/roars/
```

On Delta (one-time setup):
```bash
cd ~/roars
curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p $HOME/miniforge3
source $HOME/miniforge3/bin/activate
conda create -n roars python=3.11 ffmpeg -c conda-forge -y && conda activate roars
pip install openai-whisper gspread pandas jiwer openai whisper-normalizer
```
In `roars_local_config.py` on Delta, set `DRIVE_ROOT = Path.home() / "roars"` and point `SERVICE_ACCOUNT_JSON` to `~/roars/credentials.json`.

Edit `whisper_job.sh` (account, `--stamp`), then submit:
```bash
accounts                                   # find your *-delta-gpu allocation
sbatch --time=00:45:00 --partition=gpuA40x4,gpuA100x4,gpuA40x4-preempt,gpuA100x4-preempt whisper_job.sh
squeue -u $USER
tail -f roars_whisper_<jobid>.log           # expect "981 with audio" and "on cuda"
```

Run GPT-4o from the login node inside `tmux`, so it survives a dropped connection (it needs no GPU):
```bash
tmux new -s gpt     # Ctrl+B then D to detach, `tmux attach -t gpt` to return
```

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `0 with audio` / `audio_path that doesn't exist` | Audio isn't where the sheet says. Set `ROARS_PATH_MAP` or fix `DRIVE_ROOT`. |
| `OMP: Error #15` or a segfault loading Whisper | Use a fresh conda env (`roars`), not conda `base` or a venv built on it. |
| `Invalid model name` / `404 Resource not found` for `gpt-4o-transcribe` | The proxy doesn't serve the model for your key. Ask the proxy admin. |
| `RateLimitError` retries | Lower `max_concurrent_openai_requests`. |
| `WorksheetNotFound: Qwen3TTS_Regen_v0` | Run `extend_roars_data_local.py` first. |
| `rows_evaluated` higher than the number of files | The same run ran on two machines at once. Rerun with the same `--stamp`; duplicates are dropped and the latest is kept. |
| Whisper very slow | No GPU. Run it on Delta. |

## Scoring

- Text is normalized with Whisper's `EnglishTextNormalizer`.
- Corpus WER = total word errors ÷ total reference words. CER is the same at character level.
- Rows are excluded when the human transcript is invalid (empty, `n/a`, `no answer`, underscores) or the ASR returned nothing.
