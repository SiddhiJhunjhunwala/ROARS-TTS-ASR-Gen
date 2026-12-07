"""
Shared settings for running the ROARS pipeline on your own machine
(no Colab). Both scripts import this file, so edit paths here once.

You can either edit the defaults below or set the environment variables:
    ROARS_DRIVE_ROOT      -> where Google Drive appears on your machine
    ROARS_SA_JSON         -> service-account key file (Sheets access)
    OPENAI_API_KEY        -> your lab's OpenAI key
    OPENAI_BASE_URL       -> only if your lab goes through a gateway/proxy
"""

import os
from pathlib import Path

# ----------------------------
# Edit these (or set the env vars)
# ----------------------------

# Folder that corresponds to "/content/drive/MyDrive" in Colab.
#   Mac (Drive for desktop):  ~/Library/CloudStorage/GoogleDrive-<you@lab.edu>/My Drive
#   Windows:                  G:/My Drive
#   Linux (rclone mount):     wherever you mounted it, e.g. ~/gdrive
DRIVE_ROOT = Path("/Users/siddhijhunjhunwala/gdrive_mirror")
SERVICE_ACCOUNT_JSON = "/Users/siddhijhunjhunwala/keys/credentials.json"
# "service_account": ues SERVICE_ACCOUNT_JSON (share the spreadsheet with the
#                    service account's email as Editor first).
# "oauth":           opens a browser login once; needs ~/.config/gspread/credentials.json
AUTH_MODE = os.environ.get("ROARS_AUTH_MODE", "service_account")

SPREADSHEET_URL = "https://docs.google.com/spreadsheets/d/1ejhNs02uEs-87Muvdq8vJEHzdLxeBMeIC8mVzBwlfGA/edit"

# ----------------------------
# Derived paths (usually no need to edit)
# ----------------------------

PROJECT_DIR = DRIVE_ROOT / "CelerAI/Evaluations/ASR_Correction/ROARS_TTS_Correction"
AUDIO_ROOT = PROJECT_DIR / "Audio"
LOG_ROOT = PROJECT_DIR / "model_pipeline_logs"
SILENT_AUDIO_PATH = PROJECT_DIR / "synthetic_probe_audio" / "silence_2s.wav"

# Paths saved in the sheet by the Colab runs start with this prefix.
COLAB_DRIVE_PREFIX = "/content/drive/MyDrive"


def to_local_path(path_str):
    """Turns a Colab-style '/content/drive/MyDrive/...' path into a path on
    this machine. Paths that are already local are returned unchanged."""
    p = str(path_str or "").strip()
    if p.startswith(COLAB_DRIVE_PREFIX):
        rest = p[len(COLAB_DRIVE_PREFIX):].lstrip("/")
        return str(DRIVE_ROOT / rest)
    return p


def get_gspread_client():
    import gspread

    if AUTH_MODE == "oauth":
        return gspread.oauth()
    if not Path(SERVICE_ACCOUNT_JSON).exists():
        raise FileNotFoundError(
            f"Service-account key not found: {SERVICE_ACCOUNT_JSON}\n"
            "Set ROARS_SA_JSON or edit SERVICE_ACCOUNT_JSON in roars_local_config.py."
        )
    return gspread.service_account(filename=SERVICE_ACCOUNT_JSON)


def check_drive_root():
    if not DRIVE_ROOT.exists():
        raise FileNotFoundError(
            f"DRIVE_ROOT does not exist: {DRIVE_ROOT}\n"
            "Set ROARS_DRIVE_ROOT or edit DRIVE_ROOT in roars_local_config.py."
        )
