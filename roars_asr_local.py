"""
Local (non-Colab) version of the ROARS ASR / LLM transcription pipeline.

Runs one or more named experiments against a source tab, then writes:
  - Model_Outputs (hidden)  one row per run x row x stage, raw transcript
  - Row_Metrics   (hidden)  per-row WER/CER
  - Run_Summary   (visible) corpus WER/CER per tts_model x version + rollups
  - one visible "<output_label> | <run_id>" column per stage in the source tab
  - <LOG_ROOT>/<run_id>/run_config.json

Usage:
    export OPENAI_API_KEY=...            # your lab key
    python roars_asr_local.py --runs context noprompt shortprompt whisper
    python roars_asr_local.py --runs context --dry-run --max-rows 5      # smoke test
    python roars_asr_local.py --runs whisper --stamp 20261203_2200       # resume a crashed run

Outputs are saved to the sheet every FLUSH_EVERY_N_ROWS rows. If a run dies,
rerun with the same --stamp: rows already in Model_Outputs for that run_id are
skipped.
"""

import argparse
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import jiwer
import pandas as pd
from whisper_normalizer.english import EnglishTextNormalizer

from roars_local_config import (
    LOG_ROOT,
    SILENT_AUDIO_PATH,
    SPREADSHEET_URL,
    check_drive_root,
    get_gspread_client,
    to_local_path,
)

# ----------------------------
# Data source
# ----------------------------

SOURCE_WORKSHEET_NAME = "Qwen3TTS_Regen_v0"   # tab built by extend_roars_data_local.py
LANGUAGE = "English"

ROW_ID_COL = "row_id"
STUDENT_COL = "student"
STORY_COL = "story"
QUESTION_NUM_COL = "question_num"
QUESTION_TEXT_COL = "question_text"
FULL_STORY_COL = "story_text"
STORY_TITLE_COL = "story_title"                       # only used by some prompt modes
WRONG_QUESTION_COL = "wrong_question_text"            # only used by wrong_question_v1
WRONG_QUESTION_CROSS_COL = "wrong_question_text_cross_story"
MANUAL_TRANSCRIPT_COL = "student_answer"
TTS_MODEL_COL = "tts_model"
VERSION_COL = "version"
AUDIO_PATH_COL = "audio_path"
NOTES_COL = "notes"

RESULT_SHEETS = {
    "model_outputs": "Model_Outputs",
    "row_metrics": "Row_Metrics",
    "run_summary": "Run_Summary",
}

# ----------------------------
# Behaviour switches
# ----------------------------

# The original notebook EXCLUDED rows where the model returned nothing, which
# makes WER look better than it is. False = same behaviour as before (numbers
# stay comparable with your earlier runs). True = an empty transcript counts as
# deleting every reference word (WER/CER = 1.0 for that row).
COUNT_EMPTY_HYPOTHESIS_AS_ERROR = False

FLUSH_EVERY_N_ROWS = 50   # save progress to the sheet this often


# ----------------------------
# Experiments
# ----------------------------

def make_run_configs(stamp):
    common = {
        "overwrite_existing_outputs": False,
        "include_baseline_in_eval": False,
        "write_outputs_to_source_sheet": True,
        "hide_long_form_sheets": True,
    }
    return {
        "context": {
            **common,
            "run_id": f"qwenregen_v0_gpt4o_context__{stamp}",
            "pipeline_name": "GPT-4o Transcribe Context (Qwen regen v0)",
            "description": "GPT-4o Transcribe with story/question prompt, regenerated Qwen3 TTS v0.",
            "max_concurrent_openai_requests": 10,
            "stages": [{
                "stage_id": "asr",
                "kind": "openai_audio",
                "provider": "openai",
                "model": "gpt-4o-transcribe",
                "prompt_name": "story_question_exact_child_response_v1",
                "prompt_mode": "story_question_exact_child_response",
                "output_label": "GPT-4o Transcribe Context",
            }],
        },
        "noprompt": {
            **common,
            "run_id": f"qwenregen_v0_gpt4o_no_prompt__{stamp}",
            "pipeline_name": "GPT-4o Transcribe No Prompt (Qwen regen v0)",
            "description": "GPT-4o Transcribe, audio only, regenerated Qwen3 TTS v0.",
            "max_concurrent_openai_requests": 10,
            "stages": [{
                "stage_id": "asr",
                "kind": "openai_audio",
                "provider": "openai",
                "model": "gpt-4o-transcribe",
                "prompt_name": "none",
                "prompt_mode": None,
                "output_label": "GPT-4o Transcribe No Prompt",
            }],
        },
        "shortprompt": {
            **common,
            "run_id": f"qwenregen_v0_gpt4o_short_prompt_v1__{stamp}",
            "pipeline_name": "GPT-4o Transcribe Short Prompt v1 (Qwen regen v0)",
            "description": "GPT-4o Transcribe with 'Transcribe the audio.' prompt, regenerated Qwen3 TTS v0.",
            "max_concurrent_openai_requests": 10,
            "stages": [{
                "stage_id": "short_v1",
                "kind": "openai_audio",
                "provider": "openai",
                "model": "gpt-4o-transcribe",
                "prompt_name": "short_prompt_v1",
                "prompt_mode": "short_prompt_v1",
                "output_label": "GPT-4o Short Prompt v1",
            }],
        },
        "whisper": {
            **common,
            "run_id": f"qwenregen_v0_whisper_large_v3__{stamp}",
            "pipeline_name": "Whisper Large V3 (Qwen regen v0)",
            "description": "Local Whisper large-v3, regenerated Qwen3 TTS v0.",
            "max_concurrent_openai_requests": 1,
            "stages": [{
                "stage_id": "asr",
                "kind": "whisper",
                "provider": "local",
                "model": "large-v3",
                "prompt_name": "none",
                "output_label": "Whisper Large V3",
            }],
        },
    }


MODEL_OUTPUT_HEADERS = [
    "run_id", "row_id", "sheet_row", "stage_id", "stage_kind", "provider", "model",
    "prompt_name", "output_label", "transcript", "created_at", "metadata_json",
    "tts_model", "version",
]
ROW_METRIC_HEADERS = [
    "run_id", "row_id", "sheet_row", "stage_id", "output_label",
    "provider", "model", "prompt_name", "manual", "hypothesis",
    "wer", "cer", "included", "exclusion_reason",
    "tts_model", "version",
]
RUN_SUMMARY_HEADERS = [
    "run_id", "created_at", "pipeline_name", "description", "stage_id", "output_label",
    "provider", "model", "prompt_name", "tts_model", "version",
    "rows_evaluated", "corpus_wer", "corpus_cer", "dry_run",
]


# ----------------------------
# Sheet helpers
# ----------------------------

def clean_cell(x):
    return str(x).strip() if x is not None else ""


def col_to_a1(col_num):
    result = ""
    while col_num:
        col_num, rem = divmod(col_num - 1, 26)
        result = chr(65 + rem) + result
    return result


def ensure_table_worksheet(spreadsheet, title, headers, rows=1000):
    try:
        worksheet = spreadsheet.worksheet(title)
        existing = worksheet.get_all_values()
    except Exception:
        worksheet = spreadsheet.add_worksheet(title=title, rows=rows, cols=len(headers))
        worksheet.update(range_name="A1", values=[headers], value_input_option="RAW")
        return worksheet

    existing_header = [clean_cell(x) for x in existing[0]] if existing else []
    if existing_header == headers:
        return worksheet

    has_existing_data = any(any(clean_cell(cell) for cell in row) for row in existing)
    if has_existing_data:
        archive_title = f"{title}_Archive_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        worksheet.update_title(archive_title[:100])
        print(f"Archived old {title!r} sheet as {archive_title!r} because the schema changed.")
        worksheet = spreadsheet.add_worksheet(title=title, rows=rows, cols=len(headers))
    else:
        worksheet.clear()

    worksheet.update(range_name="A1", values=[headers], value_input_option="RAW")
    return worksheet


def hide_worksheet(spreadsheet, worksheet):
    spreadsheet.batch_update({
        "requests": [{
            "updateSheetProperties": {
                "properties": {"sheetId": worksheet.id, "hidden": True},
                "fields": "hidden",
            }
        }]
    })


def remove_rows_for_run(worksheet, headers, run_id):
    existing = worksheet.get_all_values()
    if not existing:
        return 0
    run_id_idx = headers.index("run_id")
    kept = [existing[0]]
    removed = 0
    for row in existing[1:]:
        value = row[run_id_idx] if run_id_idx < len(row) else ""
        if str(value) == str(run_id):
            removed += 1
        else:
            kept.append(row)
    if removed:
        worksheet.clear()
        worksheet.update(range_name="A1", values=kept, value_input_option="RAW")
    return removed


def append_rows(worksheet, rows):
    if rows:
        worksheet.append_rows(rows, value_input_option="RAW", table_range="A1")


# ----------------------------
# Text normalisation + metrics
# ----------------------------

_whisper_normalizer = EnglishTextNormalizer()


def normalize_text_for_metrics(text):
    if text is None:
        return ""
    return _whisper_normalizer(str(text)).strip()


INVALID_MANUAL_TRANSCRIPTS = {"n/a (no answer)", "no answer", "_"}


def is_invalid_manual_transcript(text):
    normalized = str(text or "").strip().lower()
    return (
        normalized == ""
        or normalized in INVALID_MANUAL_TRANSCRIPTS
        or "n/a" in normalized
        or normalized.replace("_", "").strip() == ""
    )


def error_counts(ref_norm, hyp_norm, unit):
    """Returns (errors, reference_length) for normalised, non-empty ref.
    An empty hypothesis counts as deleting the whole reference."""
    if unit == "word":
        if not hyp_norm:
            n = len(ref_norm.split())
            return n, n
        out = jiwer.process_words(ref_norm, hyp_norm)
    else:
        if not hyp_norm:
            return len(ref_norm), len(ref_norm)
        out = jiwer.process_characters(ref_norm, hyp_norm)
    n = out.hits + out.substitutions + out.deletions
    errors = out.substitutions + out.deletions + out.insertions
    return errors, n


def row_wer_cer(manual, hypothesis):
    ref = normalize_text_for_metrics(manual)
    hyp = normalize_text_for_metrics(hypothesis)
    we, wn = error_counts(ref, hyp, "word")
    ce, cn = error_counts(ref, hyp, "char")
    return (round(we / wn, 4) if wn else None, round(ce / cn, 4) if cn else None)


def corpus_wer_cer(stage_metrics_df):
    w_err = w_n = c_err = c_n = 0
    for manual, hyp in zip(stage_metrics_df["manual"], stage_metrics_df["hypothesis"]):
        ref = normalize_text_for_metrics(manual)
        if not ref:
            continue
        h = normalize_text_for_metrics(hyp)
        e, n = error_counts(ref, h, "word")
        w_err, w_n = w_err + e, w_n + n
        e, n = error_counts(ref, h, "char")
        c_err, c_n = c_err + e, c_n + n
    wer = round(w_err / w_n, 4) if w_n else None
    cer = round(c_err / c_n, 4) if c_n else None
    return wer, cer


# ----------------------------
# Dataset rows
# ----------------------------

def build_dataset_rows(source_records):
    rows = []
    n_missing_file = 0
    for sheet_row_num, rec in enumerate(source_records, start=2):  # row 1 is the header
        audio_path_str = to_local_path(rec.get(AUDIO_PATH_COL, ""))
        has_audio = bool(audio_path_str) and Path(audio_path_str).exists()
        if audio_path_str and not has_audio:
            n_missing_file += 1
        rows.append({
            "row_id": clean_cell(rec.get(ROW_ID_COL, "")),
            "sheet_row": sheet_row_num,
            "student": clean_cell(rec.get(STUDENT_COL, "")),
            "story": clean_cell(rec.get(STORY_COL, "")),
            "question_num": clean_cell(rec.get(QUESTION_NUM_COL, "")),
            "question_text": clean_cell(rec.get(QUESTION_TEXT_COL, "")),
            "full_story": clean_cell(rec.get(FULL_STORY_COL, "")),
            "story_title": clean_cell(rec.get(STORY_TITLE_COL, "")),
            "wrong_question_text": clean_cell(rec.get(WRONG_QUESTION_COL, "")),
            "wrong_question_text_cross_story": clean_cell(rec.get(WRONG_QUESTION_CROSS_COL, "")),
            "manual": clean_cell(rec.get(MANUAL_TRANSCRIPT_COL, "")),
            "tts_model": clean_cell(rec.get(TTS_MODEL_COL, "")),
            "version": clean_cell(rec.get(VERSION_COL, "")),
            "audio_path": audio_path_str if has_audio else "",
            "has_audio": has_audio,
            "notes": clean_cell(rec.get(NOTES_COL, "")),
            "baseline_transcript": "",
        })

    n_with_audio = sum(r["has_audio"] for r in rows)
    print(f"Built {len(rows)} dataset rows: {n_with_audio} with audio, "
          f"{len(rows) - n_with_audio} without (skipped, not deleted).")
    if n_missing_file:
        print(f"WARNING: {n_missing_file} rows have an audio_path that doesn't exist on this machine. "
              "Check DRIVE_ROOT in roars_local_config.py.")
    return rows


# ----------------------------
# Model runners
# ----------------------------

model_cache = {}
model_cache_lock = threading.Lock()
client_cache = {}
client_cache_lock = threading.Lock()


def utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def get_openai_client():
    with client_cache_lock:
        if "openai" not in client_cache:
            from openai import OpenAI
            client_cache["openai"] = OpenAI(
                api_key=os.environ["OPENAI_API_KEY"],
                base_url=os.environ.get("OPENAI_BASE_URL") or None,
                timeout=60.0,
                max_retries=0,
            )
    return client_cache["openai"]


def ensure_silent_audio_file(path, duration_s=2.0, sample_rate=16000):
    import wave
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * int(duration_s * sample_rate))
    return path


def build_audio_transcription_prompt(row, stage):
    prompt_mode = stage.get("prompt_mode")

    if prompt_mode == "story_question_exact_child_response":
        return f"""
This is a first-grade student answering a reading-comprehension question.

Story context:
{row["full_story"]}

Question:
{row["question_text"]}

Transcribe exactly what the child says.
Preserve incorrect grammar, repetitions, fillers, and incomplete speech.
Do not replace the child's response with the correct answer.
Use the context only to resolve words that are acoustically unclear.
""".strip()

    if prompt_mode == "strict_child_transcription_v2":
        return f"""
Transcribe only the words actually spoken in the audio.

The speaker is a young child answering this question:
{row["question_text"]}

Story context is provided only to help identify unclear names or vocabulary:
{row["full_story"]}

Strict transcription rules:
- The audio is the primary and authoritative source.
- Do not answer the question yourself.
- Do not infer, complete, correct, summarize, or rewrite the child's response.
- Do not copy an answer or sentence from the story unless those words are clearly spoken.
- Preserve fillers, repetitions, false starts, incomplete words, and incorrect grammar.
- Preserve short responses exactly, including responses such as "yeah," "I," "um," or a partial word.
- Do not expand a partial response into a complete answer.
- Do not replace a spoken pronoun or vague word with a character name.
- Do not transcribe the interviewer, the question, background speech, or story narration.
- If a word is unclear, write the closest acoustic transcription rather than guessing the expected answer.
- If no child response is audible, return an empty string.

Return only the transcription with no explanation.
""".strip()

    if prompt_mode == "low_story_impact_v3":
        return f"""
Transcribe only the young child's spoken response in the audio.

Question asked:
{row["question_text"]}

The story is titled:
{row["story_title"]}

The audio is the only source of the transcription.

Do not answer the question.
Do not infer the expected answer.
Do not replace unclear speech with words from the question or story.
Do not expand short or partial speech into a complete response.
Preserve fillers, repetitions, false starts, partial words, incorrect grammar,
and responses such as "yeah," "um," or "I."

Ignore the interviewer, the spoken question, story narration, and background speech.

If no child response is audible, return an empty string.
Return only the transcription.
""".strip()

    if prompt_mode == "short_prompt_v1":
        return "Transcribe the audio."

    if prompt_mode == "short_prompt_v2":
        return "Transcribe the audio. The audio is from K-2 grade students."

    if prompt_mode == "story_content_no_question_v1":
        return f"""
Transcribe only the young child's spoken response in the audio.

The story is titled:
{row["story_title"]}

Full story text (for resolving unclear words only):
{row["full_story"]}

The question that was asked is intentionally withheld from this prompt.
The audio is the only source of the transcription.

Do not guess what question was asked.
Do not replace unclear speech with words from the story.
Do not expand short or partial speech into a complete response.
Preserve fillers, repetitions, false starts, partial words, incorrect grammar,
and responses such as "yeah," "um," or "I."

Ignore the interviewer, story narration, and background speech.

If no child response is audible, return an empty string.
Return only the transcription.
""".strip()

    if prompt_mode in {"wrong_question_v1", "wrong_question_cross_story_v1"}:
        question_key = ("wrong_question_text" if prompt_mode == "wrong_question_v1"
                        else "wrong_question_text_cross_story")
        return f"""
Transcribe only the young child's spoken response in the audio.

Story context:
{row["full_story"]}

Question:
{row[question_key]}

The audio is the primary and authoritative source.
Do not answer the question yourself.
Do not infer, complete, correct, summarize, or rewrite the child's response.
Do not copy an answer or sentence from the story unless those words are clearly spoken.
Preserve fillers, repetitions, false starts, incomplete words, and incorrect grammar.
Preserve short responses exactly, including responses such as "yeah," "I," "um," or a partial word.
Do not expand a partial response into a complete answer.

If no child response is audible, return an empty string.
Return only the transcription with no explanation.
""".strip()

    return None


def build_llm_correction_prompt(row, stage_outputs, stage):
    input_lines = [
        f"{sid} transcript: {stage_outputs.get(sid, '')}"
        for sid in stage.get("input_stage_ids", [])
    ]
    if stage.get("include_baseline_transcript", False):
        input_lines.append(f"baseline transcript: {row.get('baseline_transcript', '')}")

    return f"""
You are reconstructing what a first-grade student most likely said in a spoken reading-comprehension answer.

Full Story:
{row["full_story"]}

Story Number:
{row["story"]}

Question Text:
{row["question_text"]}

Available transcript guesses:
{chr(10).join(input_lines)}

Task:
Return only the most likely student transcript.

Guidelines:
- Use the story/question only as context to resolve likely ASR mistakes.
- Do not grade the answer.
- Do not make the answer more complete or more correct than what the child likely said.
- Preserve stutters, repetitions, fillers, false starts, and child-like wording when likely present.
- Return only the transcript. No explanation.
""".strip()


def is_retryable_api_error(error):
    status_code = getattr(error, "status_code", None)
    return (
        status_code in {408, 409, 429, 500, 502, 503, 504}
        or type(error).__name__ in {"RateLimitError", "APITimeoutError",
                                    "APIConnectionError", "InternalServerError"}
    )


def run_whisper(row, stage):
    import torch
    import whisper

    model_name = stage["model"]
    with model_cache_lock:
        if model_name not in model_cache:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cpu":
                print("WARNING: no GPU found; Whisper large-v3 on CPU will be very slow.")
            print(f"Loading Whisper model {model_name} on {device}...")
            model_cache[model_name] = whisper.load_model(model_name, device=device)
    model = model_cache[model_name]
    result = model.transcribe(
        row["audio_path"],
        language=LANGUAGE,
        task="transcribe",
        verbose=None,
        word_timestamps=True,
        fp16=(model.device.type == "cuda"),
    )
    return result.get("text", "").strip(), {"raw_result_keys": list(result.keys())}


def run_openai_audio(row, stage):
    client = get_openai_client()
    prompt = build_audio_transcription_prompt(row, stage)
    max_retries = stage.get("max_retries", 5)
    use_silent_audio = stage.get("use_silent_audio", False)
    audio_source_path = (ensure_silent_audio_file(SILENT_AUDIO_PATH)
                         if use_silent_audio else row["audio_path"])

    for attempt in range(1, max_retries + 1):
        try:
            with open(audio_source_path, "rb") as audio_file:
                kwargs = {"model": stage["model"], "file": audio_file}
                if prompt:
                    kwargs["prompt"] = prompt
                transcript = client.audio.transcriptions.create(**kwargs, timeout=300.0)
            metadata = {"prompt_used": bool(prompt)}
            if use_silent_audio:
                metadata["used_silent_audio"] = True
            return str(getattr(transcript, "text", "")).strip(), metadata
        except Exception as exc:
            if attempt == max_retries or not is_retryable_api_error(exc):
                raise
            sleep_s = min(30, (2 ** attempt) + random.random())
            print(f"Retrying OpenAI audio request after {type(exc).__name__}; "
                  f"attempt {attempt}/{max_retries}; sleep {sleep_s:.1f}s")
            time.sleep(sleep_s)


def run_openai_llm_correction(row, stage_outputs, stage):
    client = get_openai_client()
    response = client.responses.create(
        model=stage["model"],
        input=[
            {"role": "system", "content": "Return only the reconstructed child transcript. No explanation."},
            {"role": "user", "content": build_llm_correction_prompt(row, stage_outputs, stage)},
        ],
        temperature=stage.get("temperature", 0),
    )
    return response.output_text.strip(), {"prompt_name": stage.get("prompt_name", "")}


def run_hf_llm_correction(row, stage_outputs, stage):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    model_id = stage["model"]
    cache_key = ("hf", model_id)
    with model_cache_lock:
        if cache_key not in model_cache:
            print(f"Loading HuggingFace model: {model_id}")
            quant = (BitsAndBytesConfig(load_in_4bit=True)
                     if stage.get("load_in_4bit", True) else None)
            tokenizer = AutoTokenizer.from_pretrained(model_id)
            model = AutoModelForCausalLM.from_pretrained(
                model_id, device_map="auto", quantization_config=quant)
            model_cache[cache_key] = (tokenizer, model)
    tokenizer, model = model_cache[cache_key]

    messages = [
        {"role": "system", "content": "Return only the reconstructed child transcript. No explanation."},
        {"role": "user", "content": build_llm_correction_prompt(row, stage_outputs, stage)},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True,
    ).to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=stage.get("max_new_tokens", 64),
            do_sample=stage.get("do_sample", False),
            pad_token_id=tokenizer.eos_token_id,
        )
    generated = output_ids[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip(), {
        "prompt_name": stage.get("prompt_name", "")}


def run_stage(row, stage, stage_outputs):
    kind = stage["kind"]
    if kind in {"whisper", "openai_audio"} and not row.get("audio_path"):
        return "", {"error": "missing_audio"}
    if kind == "whisper":
        return run_whisper(row, stage)
    if kind == "openai_audio":
        return run_openai_audio(row, stage)
    if kind == "openai_llm_correction":
        return run_openai_llm_correction(row, stage_outputs, stage)
    if kind == "hf_llm_correction":
        return run_hf_llm_correction(row, stage_outputs, stage)
    raise ValueError(f"Unsupported stage kind: {kind}")


# ----------------------------
# One experiment
# ----------------------------

OPENAI_PARALLEL_STAGE_KINDS = {"openai_audio", "openai_llm_correction"}


def run_experiment(sh, ws, result_ws, dataset_rows, config, dry_run):
    model_outputs_ws = result_ws["model_outputs"]
    row_metrics_ws = result_ws["row_metrics"]
    run_summary_ws = result_ws["run_summary"]
    run_id = config["run_id"]

    print("\n" + "=" * 70)
    print(f"Run: {run_id}\nPipeline: {config['pipeline_name']}\nDry run: {dry_run}")
    print("=" * 70)

    if config.get("overwrite_existing_outputs") and not dry_run:
        for wsx, headers in [(model_outputs_ws, MODEL_OUTPUT_HEADERS),
                             (row_metrics_ws, ROW_METRIC_HEADERS),
                             (run_summary_ws, RUN_SUMMARY_HEADERS)]:
            print(f"Removed {remove_rows_for_run(wsx, headers, run_id)} old rows from {wsx.title}")

    existing_keys = {
        (str(r.get("run_id", "")), str(r.get("row_id", "")), str(r.get("stage_id", "")))
        for r in model_outputs_ws.get_all_records()
    }

    # Visible output column per stage in the source tab (skipped in dry runs).
    source_output_cols = {}
    if config.get("write_outputs_to_source_sheet") and not dry_run:
        current_headers = [clean_cell(c) for c in ws.row_values(1)]
        for stage in config["stages"]:
            header_name = f"{stage.get('output_label', stage['stage_id'])} | {run_id}"
            if header_name in current_headers:
                col = current_headers.index(header_name) + 1
            else:
                col = len(current_headers) + 1
                if col > ws.col_count:
                    ws.add_cols(col - ws.col_count)
                ws.update_cell(1, col, header_name)
                current_headers.append(header_name)
                print(f"Created source output column {col_to_a1(col)}: {header_name}")
            source_output_cols[stage["stage_id"]] = col

    def process_one_row(row):
        output_rows, cell_updates, skipped = [], [], 0
        stage_outputs = {}
        if not row.get("has_audio"):
            return output_rows, cell_updates, skipped
        for stage in config["stages"]:
            key = (run_id, row["row_id"], stage["stage_id"])
            if key in existing_keys and not config.get("overwrite_existing_outputs"):
                skipped += 1
                continue
            if dry_run:
                transcript = f"[DRY RUN] would run {stage['kind']} {stage['model']}"
                metadata = {"dry_run": True}
            else:
                transcript, metadata = run_stage(row, stage, stage_outputs)
            stage_outputs[stage["stage_id"]] = transcript

            record = {
                "run_id": run_id,
                "row_id": row["row_id"],
                "sheet_row": row["sheet_row"],
                "stage_id": stage["stage_id"],
                "stage_kind": stage["kind"],
                "provider": stage.get("provider", ""),
                "model": stage.get("model", ""),
                "prompt_name": stage.get("prompt_name", ""),
                "output_label": stage.get("output_label", stage["stage_id"]),
                "transcript": transcript,
                "created_at": utc_now_iso(),
                "metadata_json": json.dumps(metadata, ensure_ascii=False),
                "tts_model": row.get("tts_model", ""),
                "version": row.get("version", ""),
            }
            output_rows.append([record[h] for h in MODEL_OUTPUT_HEADERS])
            col = source_output_cols.get(stage["stage_id"])
            if col:
                cell_updates.append({"range": f"{col_to_a1(col)}{row['sheet_row']}",
                                     "values": [[transcript]]})
        return output_rows, cell_updates, skipped

    pending_outputs, pending_cells, dry_outputs = [], [], []
    stats = {"done": 0, "failed": 0, "skipped_existing": 0, "outputs": 0}

    def collect(output_rows, cell_updates, skipped):
        stats["skipped_existing"] += skipped
        stats["outputs"] += len(output_rows)
        if dry_run:
            dry_outputs.extend(output_rows)
            return
        pending_outputs.extend(output_rows)
        pending_cells.extend(cell_updates)

    def flush():
        if dry_run:
            return
        append_rows(model_outputs_ws, pending_outputs)
        if pending_cells:
            ws.batch_update(pending_cells, value_input_option="RAW")
        if pending_outputs:
            print(f"  saved {len(pending_outputs)} outputs "
                  f"({stats['done']}/{len(dataset_rows)} rows done)")
        pending_outputs.clear()
        pending_cells.clear()

    stage_kinds = {s["kind"] for s in config["stages"]}
    max_workers = int(config.get("max_concurrent_openai_requests", 1) or 1)
    parallel = max_workers > 1 and stage_kinds.issubset(OPENAI_PARALLEL_STAGE_KINDS)
    print(f"Processing {len(dataset_rows)} rows "
          f"({'parallel, ' + str(max_workers) + ' workers' if parallel else 'sequential'})")

    try:
        if parallel:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {executor.submit(process_one_row, row): row for row in dataset_rows}
                for future in as_completed(futures):
                    row = futures[future]
                    stats["done"] += 1
                    try:
                        collect(*future.result())
                    except Exception as exc:
                        stats["failed"] += 1
                        print(f"Row {row['sheet_row']} ({row['row_id']}) failed: "
                              f"{type(exc).__name__}: {exc}")
                    if stats["done"] % FLUSH_EVERY_N_ROWS == 0:
                        flush()
        else:
            for row in dataset_rows:
                stats["done"] += 1
                try:
                    collect(*process_one_row(row))
                except Exception as exc:
                    stats["failed"] += 1
                    print(f"Row {row['sheet_row']} ({row['row_id']}) failed: "
                          f"{type(exc).__name__}: {exc}")
                if stats["done"] % FLUSH_EVERY_N_ROWS == 0:
                    flush()
    finally:
        flush()  # keep whatever finished, even on Ctrl+C or a crash

    print(f"Rows considered: {stats['done']} | new outputs: {stats['outputs']} | "
          f"already done (skipped): {stats['skipped_existing']} | failed rows: {stats['failed']}")
    if stats["failed"] and stats["outputs"] == 0 and not dry_run:
        print("WARNING: every row failed. Check the model name, OPENAI_API_KEY and OPENAI_BASE_URL.")

    # ---------- Evaluate ----------
    outputs_df = pd.DataFrame(model_outputs_ws.get_all_records())
    if outputs_df.empty:
        outputs_df = pd.DataFrame(columns=MODEL_OUTPUT_HEADERS)
    current_outputs = outputs_df[outputs_df["run_id"].astype(str) == run_id].copy()
    # If the same row was transcribed twice (e.g. two machines ran the same
    # run at once), score it only once: keep the most recent transcript.
    n_before = len(current_outputs)
    current_outputs["row_id"] = current_outputs["row_id"].astype(str)
    current_outputs = (current_outputs.sort_values("created_at", kind="stable")
                       .drop_duplicates(["row_id", "stage_id"], keep="last"))
    if len(current_outputs) < n_before:
        print(f"Ignoring {n_before - len(current_outputs)} duplicate outputs "
              "(same row transcribed more than once; kept the latest).")
    if dry_run and dry_outputs:
        current_outputs = pd.concat(
            [current_outputs, pd.DataFrame(dry_outputs, columns=MODEL_OUTPUT_HEADERS)],
            ignore_index=True)

    row_lookup = {row["row_id"]: row for row in dataset_rows}
    metric_rows = []
    for _, out in current_outputs.iterrows():
        row = row_lookup.get(str(out["row_id"]))
        if not row:
            continue
        manual = row["manual"]
        hypothesis = str(out.get("transcript", "") or "")
        exclusion_reason = ""
        if is_invalid_manual_transcript(manual):
            exclusion_reason = "invalid_manual_transcript"
        elif not normalize_text_for_metrics(manual):
            exclusion_reason = "empty_reference_after_normalization"
        elif hypothesis.startswith("[DRY RUN]"):
            exclusion_reason = "dry_run_hypothesis"
        elif not hypothesis.strip() and not COUNT_EMPTY_HYPOTHESIS_AS_ERROR:
            exclusion_reason = "empty_hypothesis"
        included = exclusion_reason == ""

        wer_value, cer_value = row_wer_cer(manual, hypothesis) if included else (None, None)
        metric = {
            "run_id": run_id,
            "row_id": row["row_id"],
            "sheet_row": row["sheet_row"],
            "stage_id": out.get("stage_id", ""),
            "output_label": out.get("output_label", ""),
            "provider": out.get("provider", ""),
            "model": out.get("model", ""),
            "prompt_name": out.get("prompt_name", ""),
            "manual": manual,
            "hypothesis": hypothesis,
            "wer": "" if wer_value is None else wer_value,
            "cer": "" if cer_value is None else cer_value,
            "included": included,
            "exclusion_reason": exclusion_reason,
            "tts_model": row.get("tts_model", ""),
            "version": row.get("version", ""),
        }
        metric_rows.append([metric[h] for h in ROW_METRIC_HEADERS])

    metrics_df = pd.DataFrame(metric_rows, columns=ROW_METRIC_HEADERS)
    print(f"Metric rows: {len(metrics_df)} "
          f"(included: {int(metrics_df['included'].sum()) if len(metrics_df) else 0})")
    if len(metrics_df):
        print(metrics_df["exclusion_reason"].replace("", "included").value_counts().to_string())

    if not dry_run:
        removed = remove_rows_for_run(row_metrics_ws, ROW_METRIC_HEADERS, run_id)
        append_rows(row_metrics_ws, metric_rows)
        print(f"Row_Metrics: replaced {removed} old rows, wrote {len(metric_rows)}.")

    # ---------- Summary ----------
    def summary_record(stage, stage_metrics, tts_model, version):
        cw, cc = corpus_wer_cer(stage_metrics)
        rec = {
            "run_id": run_id,
            "created_at": utc_now_iso(),
            "pipeline_name": config.get("pipeline_name", ""),
            "description": config.get("description", ""),
            "stage_id": stage["stage_id"],
            "output_label": stage.get("output_label", stage["stage_id"]),
            "provider": stage.get("provider", ""),
            "model": stage.get("model", ""),
            "prompt_name": stage.get("prompt_name", ""),
            "tts_model": tts_model,
            "version": version,
            "rows_evaluated": int(len(stage_metrics)),
            "corpus_wer": "" if cw is None else cw,
            "corpus_cer": "" if cc is None else cc,
            "dry_run": dry_run,
        }
        return [rec[h] for h in RUN_SUMMARY_HEADERS]

    summary_rows = []
    for stage in config["stages"]:
        sm = metrics_df[(metrics_df["stage_id"].astype(str) == stage["stage_id"])
                        & (metrics_df["included"] == True)].copy()  # noqa: E712
        for tts_model, per_model in sm.groupby("tts_model"):
            for version, per_version in per_model.groupby("version"):
                summary_rows.append(summary_record(stage, per_version, tts_model, str(version)))
            summary_rows.append(summary_record(stage, per_model, tts_model, "ALL_VERSIONS"))
        summary_rows.append(summary_record(stage, sm, "ALL_MODELS", "ALL_VERSIONS"))

    summary_df = pd.DataFrame(summary_rows, columns=RUN_SUMMARY_HEADERS)
    print(summary_df[["output_label", "tts_model", "version", "rows_evaluated",
                      "corpus_wer", "corpus_cer"]].to_string(index=False))

    if not dry_run:
        removed = remove_rows_for_run(run_summary_ws, RUN_SUMMARY_HEADERS, run_id)
        append_rows(run_summary_ws, summary_rows)
        print(f"Run_Summary: replaced {removed} old rows, wrote {len(summary_rows)}.")

        log_dir = LOG_ROOT / run_id
        log_dir.mkdir(parents=True, exist_ok=True)
        with open(log_dir / "run_config.json", "w", encoding="utf-8") as f:
            json.dump({**config, "dry_run": dry_run,
                       "source_worksheet": SOURCE_WORKSHEET_NAME,
                       "count_empty_hypothesis_as_error": COUNT_EMPTY_HYPOTHESIS_AS_ERROR},
                      f, ensure_ascii=False, indent=2)
        print("Saved run config:", log_dir / "run_config.json")


# ----------------------------
# Main
# ----------------------------

def main():
    parser = argparse.ArgumentParser(description="ROARS ASR pipeline (local).")
    parser.add_argument("--runs", nargs="+", default=["context", "noprompt", "shortprompt", "whisper"],
                        help="Which experiments to run: context, noprompt, shortprompt, whisper")
    parser.add_argument("--stamp", default=None,
                        help="Reuse a run_id timestamp to resume a run (default: now)")
    parser.add_argument("--dry-run", action="store_true", help="Don't call models or write to sheets")
    parser.add_argument("--max-rows", type=int, default=None, help="Only process the first N rows")
    parser.add_argument("--source-tab", default=SOURCE_WORKSHEET_NAME)
    args = parser.parse_args()

    stamp = args.stamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    configs = make_run_configs(stamp)
    unknown = [r for r in args.runs if r not in configs]
    if unknown:
        parser.error(f"Unknown run(s) {unknown}. Choose from {list(configs)}")
    needs_openai = any(s["kind"].startswith("openai")
                       for r in args.runs for s in configs[r]["stages"])
    if needs_openai and not args.dry_run and not os.environ.get("OPENAI_API_KEY"):
        parser.error("OPENAI_API_KEY is not set.")

    print(f"Run stamp: {stamp}   (to resume, rerun with --stamp {stamp})")

    check_drive_root()
    gc = get_gspread_client()
    sh = gc.open_by_url(SPREADSHEET_URL)
    ws = sh.worksheet(args.source_tab)
    source_records = ws.get_all_records()
    print(f"Source tab {ws.title!r}: {len(source_records)} rows")

    result_ws = {
        key: ensure_table_worksheet(sh, RESULT_SHEETS[key], headers)
        for key, headers in [("model_outputs", MODEL_OUTPUT_HEADERS),
                             ("row_metrics", ROW_METRIC_HEADERS),
                             ("run_summary", RUN_SUMMARY_HEADERS)]
    }
    if not args.dry_run:
        hide_worksheet(sh, result_ws["model_outputs"])
        hide_worksheet(sh, result_ws["row_metrics"])

    dataset_rows = build_dataset_rows(source_records)
    if args.max_rows:
        dataset_rows = dataset_rows[: args.max_rows]
        print(f"Limited to first {len(dataset_rows)} rows.")

    for name in args.runs:
        run_experiment(sh, ws, result_ws, dataset_rows, configs[name], args.dry_run)

    print(f"\nAll done. Stamp: {stamp}")


if __name__ == "__main__":
    main()