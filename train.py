"""LoRA fine-tuning for Stage 1 record-to-JSON extraction.

When multiple CUDA devices are available, the base model is sharded across
them in a single process.
"""
import argparse
import inspect
import json
import os
import random
from pathlib import Path

import pandas as pd
from prompts import PROMPT, SYSTEM_PROMPT


def patch_cross_device_loss(torch_module, loss_utils):
    """Patch loss normalization for models sharded across multiple GPUs."""
    original = loss_utils.fixed_cross_entropy
    if getattr(original, "_referral_cross_device_safe", False):
        return

    def fixed_cross_entropy(source, target, num_items_in_batch=None, ignore_index=-100, **kwargs):
        if torch_module.is_tensor(num_items_in_batch):
            num_items_in_batch = num_items_in_batch.to(source.device)
        return original(
            source, target, num_items_in_batch=num_items_in_batch,
            ignore_index=ignore_index, **kwargs,
        )

    fixed_cross_entropy._referral_cross_device_safe = True
    loss_utils.fixed_cross_entropy = fixed_cross_entropy


def read_table(path):
    if Path(path).suffix.lower() == ".xlsx":
        return pd.read_excel(path, dtype=str, keep_default_na=False)
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def load_data(args):
    """Read the training rows and apply the requested selection or overrides."""
    frame = read_table(args.data_file)
    train = []
    for index, row in frame.iterrows():
        text = row[args.input_col].strip()
        if not text:
            raise ValueError(f"Empty training input at CSV row {index + 2}")
        train.append({"input": text, "target": row[args.target_col], "csv_row": int(index) + 2})
    random.Random(args.seed).shuffle(train)
    if getattr(args, "override_file", None):
        # Keep reference targets for the selected rows; apply JSONL overrides by CSV row.
        size = len(train) if args.train_size == "all" else int(args.train_size)
        by_row = {t["csv_row"]: t for t in train}
        extra = []
        for line in Path(args.override_file).read_text(encoding="utf-8").splitlines():
            if line.strip():
                o = json.loads(line)
                extra.append({**by_row[int(o["csv_row"])], "target": o["target"]})
        train = train[:size] + extra
    elif getattr(args, "select_file", None):
        # Keep only the CSV rows listed in select_file, preserving their order.
        ids = [int(x) for x in Path(args.select_file).read_text().split()]
        by_row = {t["csv_row"]: t for t in train}
        train = [by_row[i] for i in ids]
    else:
        size = len(train) if args.train_size == "all" else int(args.train_size)
        if not 1 <= size <= len(train):
            raise ValueError(f"train_size must be 1..{len(train)} or all")
        train = train[:size]
    audit = {
        "source_rows": len(frame), "train_rows": len(train),
        "prompt_version": args.prompt_version,
        "input_col": args.input_col, "target_col": args.target_col, "seed": args.seed,
    }
    return train, audit


FIELD_GROUPS = {
    "extract": ["DIAGNOSIS", "PROC", "MEDS"],
    "easy": ["VA", "IOP_OD", "IOP_OD_METHOD", "IOP_OS", "IOP_OS_METHOD", "REFERRING_DOCTOR"],
    "narrative": ["REFERRAL_REASON"],
}
FIELD_ORDER = FIELD_GROUPS["extract"][:2] + ["MEDS"] + ["VA", "IOP_OD", "IOP_OD_METHOD", "IOP_OS",
                                                         "IOP_OS_METHOD", "REFERRING_DOCTOR", "REFERRAL_REASON"]


def field_value_spans(target):
    """Return character spans for JSON field values, excluding keys and separators."""
    import re
    starts = []
    for k in FIELD_ORDER:
        m = re.search(r'"%s":' % k, target)
        if not m:
            return None
        starts.append((k, m.start(), m.end()))
    spans = []
    for i, (k, ks, ve) in enumerate(starts):
        end = starts[i + 1][1] if i + 1 < len(starts) else len(target)
        while end > ve and target[end - 1] in " \n,":
            end -= 1
        if i + 1 == len(starts):  # last field: exclude the closing brace
            while end > ve and target[end - 1] in " \n}":
                end -= 1
        spans.append((k, ve, end))
    return spans


def token_weights(offsets, t0, target, w):
    """Assign loss weights to tokens based on their target JSON field."""
    group_of = {f: g for g, fs in FIELD_GROUPS.items() for f in fs}
    wmap = {"extract": w["extract"], "easy": w["easy"], "narrative": w["narr"]}
    spans = field_value_spans(target)
    out = []
    for cs, ce in offsets:
        rel = cs - t0
        if rel < 0:
            out.append(0.0)
        elif rel >= len(target):
            out.append(1.0)  # end-of-turn token after the target: keep learning to stop
        else:
            val = w["struct"]
            for k, vs, ve in (spans or []):
                if vs <= rel < ve:
                    val = wmap[group_of[k]]
                    break
            out.append(val)
    return out


def encode_example(item, tokenizer, args):
    # Match the prompt construction used by run.py.
    template = PROMPT["stage1"][args.prompt_version]
    system_text = SYSTEM_PROMPT.get("stage1")
    user_text = template.replace("{input}", item["input"])
    content = f"{system_text}\n\n{user_text}" if system_text else user_text
    messages = [{"role": "user", "content": content}]
    prefix = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
    full = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": item["target"]}],
        tokenize=False, add_generation_prompt=False, enable_thinking=False)
    if not full.startswith(prefix) or not full[len(prefix):].startswith(item["target"]):
        raise ValueError("This chat template is not compatible with the assistant-only training mask")
    prompt_ids = tokenizer.encode(prefix, add_special_tokens=False)
    input_ids = tokenizer.encode(full, add_special_tokens=False)
    if input_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError("Tokenizer boundary crosses the prompt/target boundary")
    if len(input_ids) > args.max_length:
        raise ValueError(f"CSV row {item['csv_row']}: {len(input_ids)} tokens exceed max_length; not truncated")
    labels = [-100] * len(prompt_ids) + input_ids[len(prompt_ids):]
    if len(input_ids) == len(prompt_ids):
        raise ValueError("No target tokens to train")
    feature = {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}
    if args.loss_mode != "mean":
        enc = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
        assert enc["input_ids"] == input_ids, "offset-mapping tokenization differs from training tokenization"
        w = {"struct": args.w_struct, "easy": args.w_easy, "extract": args.w_extract, "narr": args.w_narr}
        feature["weights"] = token_weights(enc["offset_mapping"], len(prefix), item["target"], w)
    return feature


class DataCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        import torch
        width = max(len(item["input_ids"]) for item in features)
        padding = {"input_ids": self.pad_token_id, "attention_mask": 0, "labels": -100}
        batch = {key: torch.tensor(
            [item[key] + [pad] * (width - len(item[key])) for item in features], dtype=torch.long)
            for key, pad in padding.items()}
        if "weights" in features[0]:
            batch["weights"] = torch.tensor(
                [item["weights"] + [0.0] * (width - len(item["weights"])) for item in features], dtype=torch.float32)
        return batch


def make_weighted_trainer(Trainer, args):
    """Trainer with optional field weights and hard-example filtering."""
    import torch
    import torch.nn.functional as F

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            weights = inputs.pop("weights")
            labels = inputs.pop("labels")
            out = model(**inputs)
            logits = out.logits[:, :-1].float()
            tgt = labels[:, 1:].to(logits.device)
            w = weights[:, 1:].to(logits.device)
            mask = (tgt != -100)
            ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.clamp(min=0).reshape(-1),
                                 reduction="none").view_as(tgt)
            if args.loss_mode in ("hard", "field_hard"):
                p = torch.exp(-ce.detach())
                w = w * (p <= args.hard_tau).float()  # drop already well-predicted tokens
            loss_sum = (ce * w * mask).sum()
            if num_items_in_batch is not None:
                denom = torch.as_tensor(num_items_in_batch, device=loss_sum.device, dtype=loss_sum.dtype)
                loss = loss_sum / denom
            else:
                loss = loss_sum / mask.sum().clamp(min=1) / self.args.gradient_accumulation_steps
            return (loss, out) if return_outputs else loss

    return WeightedTrainer


def gpu0_cap_kwargs(num_gpus):
    """Return optional per-GPU memory limits from the environment."""
    caps = os.environ.get("GPU_MAX_GIB")  # e.g. "9,17,17,11"; takes precedence over GPU0_MAX_GIB
    if num_gpus >= 2 and caps:
        vals = caps.split(",")
        assert len(vals) == num_gpus, f"GPU_MAX_GIB has {len(vals)} values but {num_gpus} GPUs are visible"
        return {"max_memory": {i: f"{v}GiB" for i, v in enumerate(vals)}}
    cap = os.environ.get("GPU0_MAX_GIB")
    if num_gpus < 2 or not cap:
        return {}
    return {"max_memory": {0: f"{cap}GiB", **{i: "21GiB" for i in range(1, num_gpus)}}}


def training(args):
    train_rows, audit = load_data(args)
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    if args.dry_run:
        print("DRY RUN: only data/target preparation checked; no model/tokenizer/GPU loaded.")
        return
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("Launch this script directly with python, not torchrun/accelerate; "
                          "multi-GPU is handled internally via device_map in a single process.")
    if min(args.epochs, args.learning_rate, args.batch_size, args.gradient_accumulation_steps,
           args.max_length, args.lora_r, args.lora_alpha) <= 0:
        raise ValueError("Training hyperparameters must be positive")
    out = Path(args.output_path)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("output_path is not empty; use a new path")
    manifest_path = out / "training_manifest.json"
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments, set_seed
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for training; --dry_run only checks the data")
    if args.dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This GPU does not support bfloat16; use --dtype float16")
    num_gpus = torch.cuda.device_count()
    if num_gpus > 1:
        # Work around Transformers 4.52 loss normalization on sharded models.
        from transformers.loss import loss_utils
        patch_cross_device_loss(torch, loss_utils)
    set_seed(args.seed)
    config = AutoConfig.from_pretrained(args.model_name_or_path, revision=args.revision,
                                        trust_remote_code=args.trust_remote_code)
    revision = getattr(config, "_commit_hash", None) or args.revision
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, revision=revision,
                                              trust_remote_code=args.trust_remote_code)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer needs an EOS or padding token")
        tokenizer.pad_token = tokenizer.eos_token
    # Check the complete targets before allocating model weights.
    if args.drop_overlong:
        train_features = []
        for r in train_rows:
            try:
                train_features.append(encode_example(r, tokenizer, args))
            except ValueError as e:
                if "exceed max_length" not in str(e):
                    raise
                print(f"(!) dropped over-length sample: {e}", flush=True)
        print(f"training samples {len(train_features)}/{len(train_rows)} (max_length={args.max_length})", flush=True)
    else:
        train_features = [encode_example(r, tokenizer, args) for r in train_rows]
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path, config=config, revision=revision,
        torch_dtype=getattr(torch, args.dtype), trust_remote_code=args.trust_remote_code,
        device_map="balanced" if num_gpus > 1 else {"": torch.cuda.current_device()},
        **gpu0_cap_kwargs(num_gpus))
    model.config.use_cache = False
    print("weights per GPU (GiB):", [round(torch.cuda.memory_allocated(i) / 2**30, 1) for i in range(torch.cuda.device_count())], flush=True)
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    projection_names = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    targets = [name for name, module in model.named_modules()
               if name.rsplit(".", 1)[-1] in projection_names and hasattr(module, "weight")
               and not any(word in name.lower() for word in ("vision", "visual"))]
    if not targets:
        raise ValueError("No supported LoRA projection modules found in this model")
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", target_modules=targets, r=args.lora_r, lora_alpha=args.lora_alpha,
        lora_dropout=0.05, bias="none"))
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    train_options = {
        "output_dir": str(out), "num_train_epochs": args.epochs, "learning_rate": args.learning_rate,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps, "gradient_checkpointing": True,
        "save_strategy": "epoch", "save_total_limit": 2, "logging_steps": 5,
        "bf16": args.dtype == "bfloat16", "fp16": args.dtype == "float16", "optim": "adamw_torch",
        "report_to": "none", "remove_unused_columns": False, "label_names": ["labels"],
        "seed": args.seed, "data_seed": args.seed,
    }
    processor_key = "processing_class" if "processing_class" in inspect.signature(Trainer).parameters else "tokenizer"
    TrainerCls = make_weighted_trainer(Trainer, args) if args.loss_mode != "mean" else Trainer
    trainer = TrainerCls(
        model=model, args=TrainingArguments(**train_options),
        train_dataset=train_features,
        data_collator=DataCollator(tokenizer.pad_token_id), **{processor_key: tokenizer})
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "settings": vars(args), "audit": audit, "status": "running",
        "base_model": args.model_name_or_path, "resolved_revision": revision,
        "transformers_version": transformers.__version__,
        "max_training_tokens": max(len(r["input_ids"]) for r in train_features),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        result = trainer.train()
        trainer.save_model(str(out))
        tokenizer.save_pretrained(out)
        trainer.save_state()
        manifest.update(status="complete", metrics=result.metrics)
    except Exception as error:
        manifest.update(status="failed", error_type=type(error).__name__)
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="LoRA SFT using original referral prompts")
    parser.add_argument("--data_file", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--prompt_version", choices=sorted(PROMPT["stage1"]), default="stage1",
                         help="prompt version in prompts/stage1/")
    parser.add_argument("--input_col", default="referral_input")
    parser.add_argument("--target_col", default="referral_json")
    parser.add_argument("--train_size", default="all")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--drop_overlong", action="store_true", help="drop samples longer than max_length instead of raising")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--revision")
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--loss_mode", choices=["mean", "field", "hard", "field_hard"], default="mean",
                        help="mean (default) / field (weighted) / hard (drop easy tokens) / field_hard")
    parser.add_argument("--w_struct", type=float, default=1.0, help="weight of structure tokens")
    parser.add_argument("--w_easy", type=float, default=1.0, help="weight of easy fields (VA, IOP*, REFERRING_DOCTOR)")
    parser.add_argument("--w_extract", type=float, default=1.0, help="weight of DIAGNOSIS / PROC / MEDS")
    parser.add_argument("--w_narr", type=float, default=1.0, help="weight of REFERRAL_REASON")
    parser.add_argument("--hard_tau", type=float, default=0.9, help="hard mode: drop tokens whose probability exceeds this")
    parser.add_argument("--override_file", default=None, help="jsonl (csv_row, target): extra rows trained with the given target")
    parser.add_argument("--select_file", default=None, help="file with the csv_row numbers to train on")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    training(parse_args())
