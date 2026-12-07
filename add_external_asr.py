"""
Adds the fine-tuned ASR transcripts (JSONL files) to the Qwen3TTS_Regen_v0 tab
as columns asr_parakeet_ft and asr_qwen3asr_ft, matched by audio filename.
Only version-0 records are used (the tab only has v0).

Put the .jsonl files in the same folder as this script, then:
    python add_external_asr.py
"""

import json
import re
import sys
from pathlib import Path

from roars_local_config import SPREADSHEET_URL, get_gspread_client

TAB = "Qwen3TTS_Regen_v0"
HERE = Path(__file__).resolve().parent

# {column name in the sheet: jsonl file}
SOURCES = {
    "asr_parakeet_ft": HERE / "wer_parakeet_ft_qwen3tts_xvec_full_roars.jsonl",
    "asr_qwen3asr_ft": HERE / "wer_qwen3asr_mm_qwen3tts_xvec_full_roars.jsonl",
}
VERSIONS = {"0"}

KEY_RE = re.compile(r"_(?P<student>[A-Za-z0-9]+)_s0*(?P<story>\d+)_Q0*(?P<q>\d+)_v0*(?P<v>\d+)$", re.I)


def parse_key(name):
    """'roars_AT002879_s1_Q1_v0(.wav)' -> ('AT002879', '1', '1', '0')"""
    m = KEY_RE.search(Path(str(name)).stem)
    return (m["student"], m["story"], m["q"], m["v"]) if m else None


def col_to_a1(n):
    s = ""
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def main():
    for col, path in SOURCES.items():
        if not path.exists():
            sys.exit(f"File not found for {col}: {path}")

    gc = get_gspread_client()
    ws = gc.open_by_url(SPREADSHEET_URL).worksheet(TAB)
    values = ws.get_all_values()
    header = [h.strip() for h in values[0]]
    rows = values[1:]
    fn_idx = header.index("audio_filename")

    row_by_key = {}
    for i, r in enumerate(rows):
        fn = r[fn_idx] if fn_idx < len(r) else ""
        k = parse_key(fn) if fn else None
        if k:
            row_by_key[k] = i
    print(f"{TAB}: {len(rows)} rows, {len(row_by_key)} with an audio file.")

    for col, path in SOURCES.items():
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        column = [""] * len(rows)
        matched, unmatched, other_versions = 0, [], 0
        for rec in records:
            k = parse_key(rec.get("out_key", ""))
            if k is None:
                unmatched.append(rec.get("out_key"))
                continue
            if k[3] not in VERSIONS:
                other_versions += 1
                continue
            i = row_by_key.get(k)
            if i is None:
                unmatched.append(rec.get("out_key"))
                continue
            column[i] = str(rec.get("pred_text", "") or "")
            matched += 1

        if col in header:
            col_num = header.index(col) + 1
        else:
            header.append(col)
            col_num = len(header)
            if col_num > ws.col_count:
                ws.add_cols(col_num - ws.col_count)
        ws.update(
            range_name=f"{col_to_a1(col_num)}1:{col_to_a1(col_num)}{len(rows) + 1}",
            values=[[col]] + [[v] for v in column],
            value_input_option="RAW",
        )
        print(f"{col}: {matched} transcripts written from {path.name} "
              f"(skipped {other_versions} non-v0 records; {len(unmatched)} unmatched).")
        if unmatched:
            print("  unmatched examples:", unmatched[:5])
        missing = len(row_by_key) - matched
        if missing:
            print(f"  WARNING: {missing} rows with audio got no transcript from this file.")


if __name__ == "__main__":
    main()
