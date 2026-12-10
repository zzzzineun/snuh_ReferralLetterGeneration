"""Run Stage 1 extraction, Stage 2 generation, or a single-stage baseline."""

import argparse
import json
import os
import random
import re
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp
from tqdm import tqdm
from huggingface_hub import login
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

from prompts import PROMPT, SYSTEM_PROMPT

RESULTS_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def sanitize(name):
    return name.replace("/", "_")


def load_model(model_name, gpu_memory_utilization, max_model_len, max_num_seqs=4, enable_lora=False):
    print(f"Loading {model_name}" + (" (LoRA enabled)" if enable_lora else ""))
    t0 = time.time()
    num_gpus = torch.cuda.device_count()
    model = LLM(model=model_name, tensor_parallel_size=max(num_gpus, 1),
                trust_remote_code=True, max_num_seqs=max_num_seqs, enforce_eager=True,
                gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len,
                enable_lora=enable_lora, max_loras=2 if enable_lora else 1)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    print(f"Loaded ({time.time() - t0:.1f}s)")
    return model, tokenizer


def make_lora_request(name, int_id, path):
    return LoRARequest(lora_name=name, lora_int_id=int_id, lora_path=path) if path else None


def build_prompt(tokenizer, stage, prompt_version, input_text):
    template = PROMPT[stage][prompt_version]
    system_text = SYSTEM_PROMPT.get(stage)
    user_text = template.replace("{input}", (input_text or "").strip())
    # Gemma-2 chat templates have no system role: prepend the system text to the user turn.
    content = f"{system_text}\n\n{user_text}" if system_text else user_text
    messages = [{"role": "user", "content": content}]
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def generate(model, prompts, temperature, max_tokens, seed, chunk_size, desc, lora_request=None):
    set_seed(seed)
    sampling_params = SamplingParams(temperature=temperature, max_tokens=max_tokens, stop=["<eos>"])
    texts = []
    t0 = time.time()
    for i in tqdm(range(0, len(prompts), chunk_size), desc=desc):
        outputs = model.generate(prompts[i:i + chunk_size], sampling_params, lora_request=lora_request)
        texts.extend(o.outputs[0].text for o in outputs)
    return texts, time.time() - t0


def save_results(out_dir, indices, patient_ids, inputs, predictions, meta, raw=None):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame({"index": indices, "patient_id": patient_ids, "input": inputs, "prediction": predictions})
    if raw is not None:
        df["raw"] = raw
    df = df.map(lambda x: x.replace("\x00", "") if isinstance(x, str) else x)
    df.to_csv(os.path.join(out_dir, "predictions.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(out_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump({**meta, "timestamp": datetime.now().isoformat(), "n_samples": len(indices)},
                   f, ensure_ascii=False, indent=2)
    print(f"Saved: {out_dir}")


def load_csv(path, start_index, end_index):
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    end = end_index if end_index is not None else len(df)
    return df.iloc[start_index:min(end, len(df))].reset_index(drop=True)


def index_and_patient_cols(df, index_col, patient_id_col):
    indices = df[index_col].tolist() if index_col in df.columns else list(range(1, len(df) + 1))
    patient_ids = df[patient_id_col].tolist() if patient_id_col in df.columns else [""] * len(df)
    return indices, patient_ids


def stage1_source_tag(model_name, prompt_version):
    return f"stage1-{sanitize(model_name)}-{prompt_version}"


def versioned_dir(prompt_version, run_tag):
    """Append a run tag to separate adapter and base-model outputs."""
    return f"{prompt_version}_{run_tag}" if run_tag else prompt_version


def main():
    p = argparse.ArgumentParser(description="Referral letter pipeline runner (stage 1 / stage 2 / both)")
    p.add_argument("--data_file", type=str, default=None,
                    help="CSV with the records (stage 1) or with a gt_json column (--stage2_input gt_json)")
    p.add_argument("--input_col", type=str, default="record", help="record column")
    p.add_argument("--index_col", type=str, default="index")
    p.add_argument("--patient_id_col", type=str, default="patient_id")
    p.add_argument("--gt_json_col", type=str, default="gt_json")
    p.add_argument("--start_index", type=int, default=0)
    p.add_argument("--end_index", type=int, default=None)

    p.add_argument("--stage1_model", type=str, default=None, help="run stage 1 with this model")
    p.add_argument("--stage1_prompt_version", type=str, default="stage1")
    p.add_argument("--stage1_lora_path", type=str, default=None,
                    help="LoRA adapter path for stage 1 (optional)")
    p.add_argument("--stage1_run_tag", type=str, default="",
                    help="suffix of the stage-1 result folder (e.g. lora500 -> results/stage1/<model>/stage1_lora500)")
    p.add_argument("--temperature_stage1", type=float, default=0.0)
    p.add_argument("--max_tokens_stage1", type=int, default=2000)

    p.add_argument("--stage2_model", type=str, default=None, help="run stage 2 with this model")
    p.add_argument("--stage2_prompt_version", type=str, default="stage2_guided")
    p.add_argument("--stage2_lora_path", type=str, default=None,
                    help="LoRA adapter path for stage 2 (optional)")
    p.add_argument("--stage2_input", type=str, default=None,
                    help="'chain' (stage-1 output of this run) | 'gt_json' (gt_json column of --data_file) | path to a stage-1 predictions.csv")
    p.add_argument("--temperature_stage2", type=float, default=0.6)
    p.add_argument("--max_tokens_stage2", type=int, default=1500)

    p.add_argument("--single_stage_model", type=str, default=None, help="one-stage baseline: record -> letter with prompts/single_stage/<version>.txt")
    p.add_argument("--single_stage_prompt_version", type=str, default="single_stage_compact")
    p.add_argument("--max_tokens_single_stage", type=int, default=3000)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--chunk_size", type=int, default=4)
    p.add_argument("--gpu_memory_utilization", type=float, default=0.85,
                    help="vLLM GPU memory fraction")
    p.add_argument("--max_model_len", type=int, default=4096)
    p.add_argument("--max_num_seqs", type=int, default=4,
                    help="concurrent sequences (lower -> more KV-cache memory)")
    args = p.parse_args()

    if not (args.stage1_model or args.stage2_model or args.single_stage_model):
        raise SystemExit("Give --stage1_model and/or --stage2_model, or --single_stage_model.")
    if args.stage2_model and not args.stage2_input:
        raise SystemExit("--stage2_model needs --stage2_input (chain | gt_json | predictions.csv path).")

    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)
    else:
        print("(!) HF_TOKEN is not set (needed for gated models such as Gemma).")

    # LoRA must be enabled at load time, so find out first which models need it.
    lora_enabled_models = {m for m, lp in [(args.stage1_model, args.stage1_lora_path),
                                            (args.stage2_model, args.stage2_lora_path)] if m and lp}
    stage1_lora_request = make_lora_request("stage1_lora", 1, args.stage1_lora_path)
    stage2_lora_request = make_lora_request("stage2_lora", 2, args.stage2_lora_path)

    loaded = {}  # model_name -> (model, tokenizer), reused across stages

    def get_model(name):
        if name not in loaded:
            loaded[name] = load_model(name, args.gpu_memory_utilization, args.max_model_len,
                                       max_num_seqs=args.max_num_seqs, enable_lora=name in lora_enabled_models)
        return loaded[name]

    stage1_indices = stage1_patient_ids = stage1_predictions = None

    # --- stage1 ---
    if args.stage1_model:
        if not args.data_file:
            raise SystemExit("--stage1_model needs --data_file.")
        df = load_csv(args.data_file, args.start_index, args.end_index)
        indices, patient_ids = index_and_patient_cols(df, args.index_col, args.patient_id_col)
        records = df[args.input_col].tolist()

        model, tokenizer = get_model(args.stage1_model)
        prompts = [build_prompt(tokenizer, "stage1", args.stage1_prompt_version, r) for r in records]
        preds, sec = generate(model, prompts, args.temperature_stage1, args.max_tokens_stage1,
                               args.seed, args.chunk_size, desc="stage1", lora_request=stage1_lora_request)
        print(f"stage1 done ({sec:.1f}s, {sec / len(preds):.2f}s/sample)")

        out_dir = os.path.join(RESULTS_ROOT, "stage1", args.stage1_model, versioned_dir(args.stage1_prompt_version, args.stage1_run_tag))
        save_results(out_dir, indices, patient_ids, records, preds, {
            "stage": "stage1", "model": args.stage1_model, "prompt_version": args.stage1_prompt_version,
            "lora_path": args.stage1_lora_path,
            "data_file": args.data_file, "temperature": args.temperature_stage1, "seed": args.seed,
            "elapsed_sec": sec,
        })
        stage1_indices, stage1_patient_ids, stage1_predictions = indices, patient_ids, preds

    # --- stage2 ---
    if args.stage2_model:
        if args.stage2_input == "chain":
            if stage1_predictions is None:
                raise SystemExit("--stage2_input chain needs --stage1_model in the same run.")
            indices, patient_ids, stage2_inputs = stage1_indices, stage1_patient_ids, stage1_predictions
            source_tag = stage1_source_tag(args.stage1_model, versioned_dir(args.stage1_prompt_version, args.stage1_run_tag))
        elif args.stage2_input == "gt_json":
            if not args.data_file:
                raise SystemExit("--stage2_input gt_json needs --data_file with a gt_json column.")
            df = load_csv(args.data_file, args.start_index, args.end_index)
            indices, patient_ids = index_and_patient_cols(df, args.index_col, args.patient_id_col)
            stage2_inputs = df[args.gt_json_col].tolist()
            source_tag = "gt_json"
        else:
            src_df = pd.read_csv(args.stage2_input, dtype=str, keep_default_na=False, encoding="utf-8-sig")
            indices = src_df["index"].tolist()
            patient_ids = src_df["patient_id"].tolist() if "patient_id" in src_df.columns else [""] * len(src_df)
            stage2_inputs = src_df["prediction"].tolist()
            # derive the tag from results/stage1/<model>/<version>/predictions.csv
            parts = os.path.normpath(args.stage2_input).split(os.sep)
            if "stage1" in parts:
                i = parts.index("stage1")
                model_part = sanitize("/".join(parts[i + 1:-2]))
                version_part = parts[-2]
                source_tag = f"stage1-{model_part}-{version_part}"
            else:
                source_tag = "custom_" + sanitize(os.path.basename(os.path.dirname(args.stage2_input)) or "input")

        model, tokenizer = get_model(args.stage2_model)
        prompts = [build_prompt(tokenizer, "stage2", args.stage2_prompt_version, t) for t in stage2_inputs]
        preds, sec = generate(model, prompts, args.temperature_stage2, args.max_tokens_stage2,
                               args.seed, args.chunk_size, desc="stage2", lora_request=stage2_lora_request)
        print(f"stage2 done ({sec:.1f}s, {sec / len(preds):.2f}s/sample)")

        out_dir = os.path.join(RESULTS_ROOT, "stage2", args.stage2_model, args.stage2_prompt_version,
                                f"from_{source_tag}")
        save_results(out_dir, indices, patient_ids, stage2_inputs, preds, {
            "stage": "stage2", "model": args.stage2_model, "prompt_version": args.stage2_prompt_version,
            "lora_path": args.stage2_lora_path,
            "stage2_input": args.stage2_input, "source_tag": source_tag,
            "temperature": args.temperature_stage2, "seed": args.seed, "elapsed_sec": sec,
        })

    # --- one-stage baseline (record -> letter) ---
    if args.single_stage_model:
        if not args.data_file:
            raise SystemExit("--single_stage_model needs --data_file.")
        df = load_csv(args.data_file, args.start_index, args.end_index)
        indices, patient_ids = index_and_patient_cols(df, args.index_col, args.patient_id_col)
        records = df[args.input_col].tolist()
        model, tokenizer = get_model(args.single_stage_model)
        prompts = [build_prompt(tokenizer, "single_stage", args.single_stage_prompt_version, r) for r in records]
        raw, sec = generate(model, prompts, args.temperature_stage2, args.max_tokens_single_stage, args.seed, args.chunk_size, desc="single_stage")
        # Store the letter as the prediction and retain the full response in raw.
        letters = [(re.search(r"<LETTER>(.*?)(</LETTER>|$)", t, re.S).group(1) if "<LETTER>" in t else t).strip() for t in raw]
        print(f"single_stage done ({sec:.1f}s, {sec / len(raw):.2f}s/sample)")
        out_dir = os.path.join(RESULTS_ROOT, "single_stage", sanitize(args.single_stage_model), args.single_stage_prompt_version)
        save_results(out_dir, indices, patient_ids, records, letters, {
            "stage": "single_stage", "model": args.single_stage_model, "prompt_version": args.single_stage_prompt_version,
            "data_file": args.data_file, "temperature": args.temperature_stage2, "seed": args.seed, "elapsed_sec": sec,
        }, raw=raw if any("<LETTER>" in t for t in raw) else None)

    print("Done.")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
