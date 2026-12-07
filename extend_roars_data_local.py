"""
Local (non-Colab) version of extend_roars_data.

Builds a one-row-per-audio-file tab from the per-question "Raw Dataset" tab,
for the TTS model folder(s) and version(s) configured below. Set up here for
the regenerated Qwen3 TTS, version 0 only.

Every (sheet row) x (tts model) x (version) gets a row. If no audio file is
found, the row is still written with notes = "audio not found".

Run:
    python extend_roars_data_local.py
"""

import re
import sys
from pathlib import Path

import pandas as pd

from roars_local_config import (
    AUDIO_ROOT,
    SPREADSHEET_URL,
    check_drive_root,
    get_gspread_client,
)

# ----------------------------
# Config -- edit these
# ----------------------------

SOURCE_WORKSHEET_NAME = "Raw Dataset"        # per-question sheet (needs student, story, question_num, ...)
EXPANDED_SHEET_NAME = "Qwen3TTS_Regen_v0"    # NEW tab this script writes (deleted + rebuilt on rerun)

# Folder that CONTAINS the TTS model folder(s) listed in TTS_MODELS.
TTS_PARENT_DIR = Path("/Users/siddhijhunjhunwala/Downloads")
TTS_MODELS = {"audio_qwen3tts_roars_xvec_full": "qwen3tts_regen"}
VERSIONS = [0]
# {folder name on disk: label written to the sheet's tts_model column and row_id}
# The label keeps the new Qwen results separate from the old "qwen3tts" runs.

# Source sheet column names
STUDENT_COL = "student"
STORY_COL = "story"                 # numeric story number -> matches "sN" in filenames
QUESTION_NUM_COL = "question_num"   # e.g. "Q1" -> matches "QN" in filenames

# This script deletes and rebuilds EXPANDED_SHEET_NAME. Refuse to touch these.
PROTECTED_TABS = {
    "Raw Dataset", "LLM_Fixed_Transcripts", "Expanded_TTS_Dataset",
    "Model_Outputs", "Row_Metrics", "Run_Summary",
}

# Filename pattern: {word}_{student}_s{story}_Q{qnum}_v{version}.wav
# e.g. roars_AT000097_s1_Q1_v0.wav
FILENAME_RE = re.compile(
    r"^(?P<word>[A-Za-z]+)_(?P<student>[A-Za-z0-9]+)_s(?P<story>\d+)_Q(?P<qnum>\d+)_v(?P<version>\d+)\.wav$",
    re.IGNORECASE,
)


def norm_num(raw):
    """'01' -> '1', 'Q1' -> '1', 1 -> '1'. Keeps non-numeric values as-is."""
    s = str(raw).strip()
    m = re.match(r"^[Qq]?0*(\d+)$", s)
    return (m.group(1) or "0") if m else s


def build_audio_lookup(parent_dir, tts_models):
    """Indexes (folder, student, story, qnum, version) -> Path for every .wav
    under each model folder (subfolders like v0/ included)."""
    lookup = {}
    unparsed = []
    duplicates = []
    for folder in tts_models:
        model_dir = parent_dir / folder
        if not model_dir.exists():
            print(f"WARNING: model folder not found: {model_dir}")
            continue
        n_files = 0
        for p in model_dir.rglob("*"):
            if not p.is_file() or p.suffix.lower() != ".wav":
                continue
            n_files += 1
            m = FILENAME_RE.match(p.name)
            if not m:
                unparsed.append(str(p))
                continue
            key = (
                folder,
                m.group("student"),
                norm_num(m.group("story")),
                norm_num(m.group("qnum")),
                norm_num(m.group("version")),
            )
            if key in lookup:
                duplicates.append((str(lookup[key]), str(p)))
            lookup[key] = p
        print(f"{folder}: found {n_files} .wav files under {model_dir}")

    if unparsed:
        print(f"WARNING: {len(unparsed)} files did not match the expected filename pattern. Examples:")
        for f in unparsed[:10]:
            print("  ", f)
    if duplicates:
        print(f"WARNING: {len(duplicates)} files map to the same key (the later one wins). Examples:")
        for a, b in duplicates[:10]:
            print(f"   {a}\n   {b}\n")
    return lookup


def build_row_id(student, label, version, story_num, qnum):
    return f"{student}_{label}_v{version}_s{story_num}_Q{qnum}"


def build_expanded_rows(sheet_df, audio_lookup, tts_models, versions):
    expanded = []
    missing = []

    for _, row in sheet_df.iterrows():
        student = str(row.get(STUDENT_COL, "")).strip()
        story_num = norm_num(row.get(STORY_COL, ""))
        qnum = norm_num(row.get(QUESTION_NUM_COL, ""))

        for folder, label in tts_models.items():
            for version in versions:
                key = (folder, student, story_num, qnum, str(version))
                audio_path = audio_lookup.get(key)

                new_row = row.to_dict()
                new_row["row_id"] = build_row_id(student, label, version, story_num, qnum)
                new_row["tts_model"] = label
                new_row["version"] = version
                new_row["audio_filename"] = audio_path.name if audio_path else ""
                new_row["audio_path"] = str(audio_path) if audio_path else ""
                new_row["notes"] = "" if audio_path else "audio not found"
                if audio_path is None:
                    missing.append(new_row["row_id"])
                expanded.append(new_row)

    print(f"Built {len(expanded)} expanded rows "
          f"({len(expanded) - len(missing)} matched, {len(missing)} missing audio).")
    if missing:
        print("Examples of rows with no audio:", missing[:10])
    return pd.DataFrame(expanded)


def write_to_sheet(gc, spreadsheet_url, sheet_name, df):
    import gspread

    if sheet_name in PROTECTED_TABS:
        raise ValueError(f"Refusing to delete and rebuild protected tab {sheet_name!r}.")

    sh = gc.open_by_url(spreadsheet_url)
    try:
        sh.del_worksheet(sh.worksheet(sheet_name))
        print(f"Deleted existing tab {sheet_name!r} (rebuilding it).")
    except gspread.exceptions.WorksheetNotFound:
        pass
    ws = sh.add_worksheet(title=sheet_name, rows=len(df) + 10, cols=len(df.columns) + 5)

    priority_cols = ["row_id", "tts_model", "version", "audio_filename", "notes", "audio_path"]
    other_cols = [c for c in df.columns if c not in priority_cols]
    df = df[priority_cols + other_cols]

    values = [df.columns.tolist()] + df.fillna("").astype(str).values.tolist()
    # RAW: values are stored exactly as text (no formulas/dates/booleans guessed by Sheets).
    ws.update(range_name="A1", values=values, value_input_option="RAW")
    ws.freeze(rows=1)
    print(f"Wrote {len(df)} rows to tab {sheet_name!r}.")
    return ws


def main():
    check_drive_root()
    gc = get_gspread_client()

    sh = gc.open_by_url(SPREADSHEET_URL)
    sheet_df = pd.DataFrame(sh.worksheet(SOURCE_WORKSHEET_NAME).get_all_records())
    print(f"Loaded {len(sheet_df)} rows from {SOURCE_WORKSHEET_NAME!r}.")

    audio_lookup = build_audio_lookup(Path(TTS_PARENT_DIR), TTS_MODELS)
    if not audio_lookup:
        sys.exit("No audio files matched. Check TTS_PARENT_DIR / TTS_MODELS and the filename pattern.")

    expanded_df = build_expanded_rows(sheet_df, audio_lookup, TTS_MODELS, VERSIONS)
    write_to_sheet(gc, SPREADSHEET_URL, EXPANDED_SHEET_NAME, expanded_df)


if __name__ == "__main__":
    main()
