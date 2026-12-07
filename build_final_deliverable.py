"""
Builds the deliverable for Jenny: every model's ASR output, with the OLD Qwen
TTS rows removed and the NEW (regenerated) Qwen rows put in their place.

Reads (never modifies):
    LLM_Fixed_Transcripts   all old rows + old ASR output columns
    Qwen3TTS_Regen_v0       new Qwen rows + new ASR output columns
    Run_Summary             only to cross-check the recomputed numbers

Writes (deleted and rebuilt each time you run this):
    Final_ASR_Outputs       one row per audio file, one clean column per ASR method
    Final_Row_Metrics       per-row WER/CER for every ASR method
    Final_Run_Summary       corpus WER/CER per ASR method x tts_model x version + rollups
    Final_Notes             what was replaced and where each column came from

Run after the new-Qwen ASR runs have finished:
    python build_final_deliverable.py
"""

import re
import sys

import pandas as pd

from roars_local_config import SPREADSHEET_URL, get_gspread_client
from roars_asr_local import error_counts, is_invalid_manual_transcript, normalize_text_for_metrics

# ----------------------------
# Config
# ----------------------------

OLD_TAB = "LLM_Fixed_Transcripts"
NEW_TAB = "Qwen3TTS_Regen_v0"
OLD_SUMMARY_TAB = "Run_Summary"

OLD_QWEN_LABEL = "qwen3tts"         # these rows are dropped (all versions)
NEW_QWEN_LABEL = "qwen3tts_regen"   # label the new rows carry

# Each ASR method: clean column name for Jenny, the old column, and the start of
# the new column's header (the full header ends with the run stamp).
METHODS = [
    {
        "name": "GPT-4o Transcribe Context",
        "old_col": "GPT-4o Transcribe Context | gpt4o_context__20260915_032700",
        "new_prefix": "GPT-4o Transcribe Context | qwenregen_v0_gpt4o_context__",
    },
    {
        "name": "GPT-4o Transcribe No Prompt",
        "old_col": "GPT-4o Transcribe No Prompt | gpt4o_no_prompt__20260915_034500",
        "new_prefix": "GPT-4o Transcribe No Prompt | qwenregen_v0_gpt4o_no_prompt__",
    },
    {
        "name": "Whisper Large V3",
        "old_col": "Whisper Large V3 | whisper_large_v3__20260915_131950",
        "new_prefix": "Whisper Large V3 | qwenregen_v0_whisper_large_v3__",
    },
]

# If a method was run more than once on the new Qwen (e.g. a 5-row test and the
# full run), the column with the most transcripts is used automatically. To pick
# one yourself: {"Whisper Large V3": "Whisper Large V3 | qwenregen_v0_whisper_large_v3__2026..."}
NEW_COLUMN_OVERRIDE = {}

# ASR outputs produced outside this pipeline (fine-tuned models, from JSONL).
# For the new Qwen rows they come from the same-named columns that
# add_external_asr.py writes into Qwen3TTS_Regen_v0 (blank if not added).
EXTERNAL_ASR_COLS = ["asr_qwen3asr_ft", "asr_parakeet_ft"]

# Set False to leave the fine-tuned columns out of the final tabs entirely.
INCLUDE_EXTERNAL_ASR = True

# Only these versions go into the final tabs.
KEEP_VERSIONS = {"0"}

# A method counts as "available" for a TTS model + version when it has
# transcripts for at least this share of the rows that have audio. Groups below
# this are left out of the summary, and the ALL_MODELS row for a method is only
# written when the method is available for every TTS model.
AVAILABLE_MIN_COVERAGE = 0.95

MANUAL_COL = "student_answer"
ROW_SPECIFIC_COLS = {"row_id", "tts_model", "version", "audio_filename", "notes", "audio_path"}

FINAL_OUTPUTS_TAB = "Final_ASR_Outputs"
FINAL_ROW_METRICS_TAB = "Final_Row_Metrics"
FINAL_SUMMARY_TAB = "Final_Run_Summary"
FINAL_NOTES_TAB = "Final_Notes"
CHUNK_ROWS = 500


# ----------------------------
# Helpers
# ----------------------------

def norm_num(raw):
    s = str(raw).strip()
    m = re.match(r"^[Qq]?0*(\d+)$", s)
    return (m.group(1) or "0") if m else s


def question_key(student, story, qnum):
    return (str(student).strip(), norm_num(story), norm_num(qnum))


def version_sort_key(v):
    s = str(v)
    return (0, int(s)) if s.isdigit() else (1, s)


def read_tab(sh, title):
    """Reads a tab as plain strings (no number/boolean guessing)."""
    values = sh.worksheet(title).get_all_values()
    if not values:
        return pd.DataFrame()
    header = [h.strip() for h in values[0]]
    seen = {}
    for i, h in enumerate(header):
        if h in seen:
            seen[h] += 1
            header[i] = f"{h}__dup{seen[h]}"
            print(f"WARNING: {title!r} has a duplicate column {h!r}; renamed to {header[i]!r}.")
        else:
            seen[h] = 0
    rows = [(r + [""] * len(header))[: len(header)] for r in values[1:]]
    df = pd.DataFrame(rows, columns=header)
    return df[(df.astype(str).apply(lambda c: c.str.strip()) != "").any(axis=1)].reset_index(drop=True)


def filled(series):
    return series.astype(str).str.strip() != ""


def pick_new_column(new_df, method):
    if method["name"] in NEW_COLUMN_OVERRIDE:
        col = NEW_COLUMN_OVERRIDE[method["name"]]
        if col not in new_df.columns:
            sys.exit(f"Override column not found in {NEW_TAB!r}: {col!r}")
        return col
    candidates = [c for c in new_df.columns if c.startswith(method["new_prefix"])]
    if not candidates:
        return None
    counts = {c: int(filled(new_df[c]).sum()) for c in candidates}
    best = max(candidates, key=lambda c: (counts[c], c))
    if len(candidates) > 1:
        print(f"  {method['name']}: {len(candidates)} new-Qwen runs found "
              f"{counts}; using the fullest one.")
    return best


# ----------------------------
# Build
# ----------------------------

def build_outputs(old_df, new_df):
    missing_old = [m["old_col"] for m in METHODS if m["old_col"] not in old_df.columns]
    if missing_old:
        sys.exit(f"These columns are missing from {OLD_TAB!r}: {missing_old}")

    method_old_cols = {m["old_col"] for m in METHODS}
    drop_cols = [c for c in old_df.columns if " | " in c and c not in method_old_cols]
    if not INCLUDE_EXTERNAL_ASR:
        drop_cols += [c for c in EXTERNAL_ASR_COLS if c in old_df.columns]
    if drop_cols:
        print(f"Leaving out columns: {drop_cols}")
    base_cols = [c for c in old_df.columns if c not in method_old_cols and c not in drop_cols]
    external_cols = [c for c in EXTERNAL_ASR_COLS if c in base_cols]

    def keep_version(df):
        return df[df["version"].astype(str).str.strip().isin(KEEP_VERSIONS)]

    old_df = keep_version(old_df)
    new_df = keep_version(new_df)
    method_names = [m["name"] for m in METHODS]

    # --- old rows, minus old Qwen ---
    is_old_qwen = old_df["tts_model"].astype(str).str.strip() == OLD_QWEN_LABEL
    old_keep = old_df[~is_old_qwen]
    print(f"{OLD_TAB} (versions {sorted(KEEP_VERSIONS)}): {len(old_df)} rows -> dropped {int(is_old_qwen.sum())} old "
          f"{OLD_QWEN_LABEL!r} rows, kept {len(old_keep)} "
          f"({sorted(old_keep['tts_model'].astype(str).unique())})")
    old_part = old_keep[base_cols].copy()
    for m in METHODS:
        old_part[m["name"]] = old_keep[m["old_col"]].values

    # --- new Qwen rows ---
    # Per-question columns missing from the new tab (e.g. classification labels)
    # are copied from any old row for the same student/story/question.
    lookup = {}
    for _, r in old_df.iterrows():
        k = question_key(r.get("student", ""), r.get("story", ""), r.get("question_num", ""))
        lookup.setdefault(k, r)

    sources = {}
    for m in METHODS:
        sources[m["name"]] = pick_new_column(new_df, m)

    new_records = []
    n_no_match = 0
    for _, r in new_df.iterrows():
        k = question_key(r.get("student", ""), r.get("story", ""), r.get("question_num", ""))
        old_match = lookup.get(k)
        if old_match is None:
            n_no_match += 1
        rec = {}
        for c in base_cols:
            if c in external_cols:
                # use the new-Qwen transcript if add_external_asr.py added it, else blank
                rec[c] = str(r[c]) if c in new_df.columns else ""
                continue
            val = str(r[c]) if c in new_df.columns else ""
            if not val.strip() and c not in ROW_SPECIFIC_COLS and old_match is not None:
                val = str(old_match.get(c, ""))
            rec[c] = val
        for m in METHODS:
            col = sources[m["name"]]
            rec[m["name"]] = str(r[col]) if col else ""
        new_records.append(rec)
    new_part = pd.DataFrame(new_records, columns=base_cols + method_names)

    print(f"{NEW_TAB}: {len(new_part)} new Qwen rows added.")
    if n_no_match:
        print(f"  WARNING: {n_no_match} new rows had no matching question in {OLD_TAB!r}; "
              "their extra per-question columns stay blank.")
    for c in external_cols:
        n = int(filled(new_part[c]).sum())
        print(f"  {c}: {n}/{len(new_part)} transcripts" + ("" if n else " (run add_external_asr.py first)"))
    for m in METHODS:
        col = sources[m["name"]]
        if col is None:
            print(f"  WARNING: no new-Qwen column for {m['name']!r} yet -> blank for new Qwen rows.")
        else:
            n = int(filled(new_part[m["name"]]).sum())
            print(f"  {m['name']}: {n}/{len(new_part)} transcripts from {col!r}")

    final_df = pd.concat([old_part, new_part], ignore_index=True)
    return final_df, sources, external_cols


def build_metrics(final_df, asr_cols):
    row_records = []
    for _, r in final_df.iterrows():
        manual = str(r.get(MANUAL_COL, ""))
        ref = normalize_text_for_metrics(manual)
        for method in asr_cols:
            hyp_raw = str(r.get(method, ""))
            reason = ""
            if is_invalid_manual_transcript(manual):
                reason = "invalid_manual_transcript"
            elif not ref:
                reason = "empty_reference_after_normalization"
            elif not hyp_raw.strip():
                reason = "empty_hypothesis"
            rec = {
                "row_id": r.get("row_id", ""),
                "tts_model": str(r.get("tts_model", "")),
                "version": str(r.get("version", "")),
                "student": r.get("student", ""),
                "story": r.get("story", ""),
                "question_num": r.get("question_num", ""),
                "asr_method": method,
                "manual": manual,
                "hypothesis": hyp_raw,
                "wer": "", "cer": "",
                "included": reason == "",
                "exclusion_reason": reason,
                "has_audio": bool(str(r.get("audio_filename", "")).strip())
                             and str(r.get("notes", "")).strip() != "audio not found",
                "has_transcript": bool(hyp_raw.strip()),
                "_we": 0, "_wn": 0, "_ce": 0, "_cn": 0,
            }
            if reason == "":
                hyp = normalize_text_for_metrics(hyp_raw)
                we, wn = error_counts(ref, hyp, "word")
                ce, cn = error_counts(ref, hyp, "char")
                rec.update(_we=we, _wn=wn, _ce=ce, _cn=cn,
                           wer=round(we / wn, 4) if wn else "",
                           cer=round(ce / cn, 4) if cn else "")
            row_records.append(rec)
    metrics = pd.DataFrame(row_records)

    def summarize(group, method, tts_model, version, coverage):
        wn, cn = group["_wn"].sum(), group["_cn"].sum()
        return {
            "asr_method": method,
            "tts_model": tts_model,
            "version": version,
            "rows_evaluated": int(group["included"].sum()),
            "transcript_coverage": coverage,
            "corpus_wer": round(group["_we"].sum() / wn, 4) if wn else "",
            "corpus_cer": round(group["_ce"].sum() / cn, 4) if cn else "",
            "tts_models_included": ", ".join(sorted(group["tts_model"].unique())),
        }

    def coverage_of(group):
        """share of rows with audio that have a transcript for this method"""
        with_audio = group[group["has_audio"]]
        if not len(with_audio):
            return 0.0
        return round(float(with_audio["has_transcript"].mean()), 4)

    summary = []
    all_tts = sorted(metrics["tts_model"].unique())
    all_versions = sorted(metrics["version"].unique(), key=version_sort_key)
    for method in asr_cols:
        mm = metrics[metrics["asr_method"] == method]
        available_tts = []
        for tts_model in all_tts:
            pm = mm[mm["tts_model"] == tts_model]
            ok_versions = []
            for version in all_versions:
                g = pm[pm["version"] == version]
                if not len(g):
                    continue
                cov = coverage_of(g)
                if cov < AVAILABLE_MIN_COVERAGE:
                    print(f"  skip {method} / {tts_model} / v{version}: "
                          f"transcripts for only {cov:.0%} of rows with audio")
                    continue
                ok_versions.append(version)
                summary.append(summarize(g[g["included"]], method, tts_model, version, cov))
            if ok_versions:
                available_tts.append(tts_model)
                if len(ok_versions) > 1:
                    g = pm[pm["version"].isin(ok_versions)]
                    summary.append(summarize(g[g["included"]], method, tts_model,
                                             "ALL_VERSIONS", coverage_of(g)))
        if available_tts and set(available_tts) == set(all_tts):
            g = mm[mm["tts_model"].isin(available_tts)]
            summary.append(summarize(g[g["included"]], method, "ALL_MODELS",
                                     "ALL_VERSIONS" if len(all_versions) > 1 else all_versions[0],
                                     coverage_of(g)))
        elif available_tts:
            missing = sorted(set(all_tts) - set(available_tts))
            print(f"  no ALL_MODELS row for {method}: not available for {missing}")
    summary_df = pd.DataFrame(summary)
    metrics_out = metrics.drop(columns=["_we", "_wn", "_ce", "_cn", "has_audio", "has_transcript"])
    return metrics_out, summary_df


def cross_check(old_summary_df, summary_df):
    """Compares recomputed numbers for the kept (non-Qwen) models against the
    old Run_Summary. They should match; differences point to a data mismatch."""
    if old_summary_df.empty:
        return
    print("\nCross-check against old Run_Summary (non-Qwen rows):")
    for m in METHODS:
        run_id = m["old_col"].split(" | ", 1)[1]
        old = old_summary_df[old_summary_df["run_id"].astype(str) == run_id]
        diffs = []
        for _, o in old.iterrows():
            tts, ver = str(o["tts_model"]), str(o["version"])
            if tts in {OLD_QWEN_LABEL, "ALL_MODELS"}:
                continue
            new = summary_df[(summary_df["asr_method"] == m["name"])
                             & (summary_df["tts_model"] == tts) & (summary_df["version"] == ver)]
            try:
                a, b = float(o["corpus_wer"]), float(new["corpus_wer"].iloc[0])
                diffs.append(abs(a - b))
            except (ValueError, IndexError, TypeError):
                continue
        if diffs:
            status = "matches" if max(diffs) < 0.002 else f"DIFFERS (max diff {max(diffs):.4f})"
            print(f"  {m['name']}: {len(diffs)} groups compared, {status}")
        else:
            print(f"  {m['name']}: nothing to compare")


def write_tab(sh, title, df):
    import gspread

    if not title.startswith("Final_"):
        raise ValueError(f"Refusing to rebuild non-Final tab {title!r}")
    try:
        sh.del_worksheet(sh.worksheet(title))
    except gspread.exceptions.WorksheetNotFound:
        pass
    ws = sh.add_worksheet(title=title, rows=len(df) + 10, cols=max(len(df.columns), 1) + 2)
    values = [list(df.columns)] + df.astype(object).where(df.notna(), "").values.tolist()
    for start in range(0, len(values), CHUNK_ROWS):
        chunk = values[start:start + CHUNK_ROWS]
        ws.update(range_name=f"A{start + 1}", values=chunk, value_input_option="RAW")
    ws.freeze(rows=1)
    print(f"Wrote {len(df)} rows to {title!r}.")


def main():
    gc = get_gspread_client()
    sh = gc.open_by_url(SPREADSHEET_URL)

    old_df = read_tab(sh, OLD_TAB)
    new_df = read_tab(sh, NEW_TAB)
    try:
        old_summary_df = read_tab(sh, OLD_SUMMARY_TAB)
    except Exception:
        old_summary_df = pd.DataFrame()

    final_df, sources, external_cols = build_outputs(old_df, new_df)
    asr_cols = external_cols + [m["name"] for m in METHODS]
    metrics_df, summary_df = build_metrics(final_df, asr_cols)
    cross_check(old_summary_df, summary_df)

    print("\nFinal summary:")
    if len(summary_df):
        print(summary_df[["asr_method", "tts_model", "version", "rows_evaluated",
                          "transcript_coverage", "corpus_wer", "corpus_cer"]].to_string(index=False))

    notes = [
        ["What this is", "ASR outputs and WER/CER for all TTS models, with the original Qwen3 TTS "
                         f"audio replaced by the regenerated Qwen3 TTS audio (label {NEW_QWEN_LABEL!r})."],
        ["Removed", f"All {OLD_QWEN_LABEL!r} rows (all versions) from {OLD_TAB!r}."],
        ["Added", f"Regenerated Qwen3 TTS from {NEW_TAB!r}."],
        ["Versions", f"Only versions {sorted(KEEP_VERSIONS)} are included, for every TTS model."],
        ["Summary rules", f"A method/TTS model/version is summarised only if it has transcripts for at least "
                          f"{AVAILABLE_MIN_COVERAGE:.0%} of rows with audio. ALL_MODELS rows only appear "
                          "for methods available for every TTS model."],
        ["External ASR columns", f"{', '.join(external_cols)}: other TTS models from {OLD_TAB!r}; "
                                 f"regenerated Qwen from the fine-tuned JSONL outputs added to {NEW_TAB!r}."],
    ]
    for m in METHODS:
        notes.append([m["name"], f"other TTS models: {m['old_col']} | regenerated Qwen: "
                                 f"{sources[m['name']] or 'NOT RUN YET'}"])
    notes.append(["Metrics", "Whisper English normaliser; corpus WER = total errors / total reference words. "
                             "Rows with an invalid reference or an empty transcript are excluded."])
    notes_df = pd.DataFrame(notes, columns=["item", "details"])

    write_tab(sh, FINAL_OUTPUTS_TAB, final_df)
    write_tab(sh, FINAL_ROW_METRICS_TAB, metrics_df)
    write_tab(sh, FINAL_SUMMARY_TAB, summary_df)
    write_tab(sh, FINAL_NOTES_TAB, notes_df)
    print("\nDone. Share the Final_* tabs with Jenny.")


if __name__ == "__main__":
    main()