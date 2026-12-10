#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SFT-600: LoRA supervised fine-tuning of the base model on the gold
solutions of the labeled GSM8K problems. The result is the starting point and
the reference policy of CSPO preference training."""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

from gsm8k import GSM8K, PromptFormatter
from rollout_pipeline import longest_common_prefix_length


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
    return rows


def save_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def torch_dtype(name: str):
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def load_tokenizer(name: str, trust_remote_code: bool, padding_side: str):
    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
        else:
            tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = padding_side
    return tokenizer


def collate(batch: list[dict[str, list[int]]], pad_id: int) -> dict[str, torch.Tensor]:
    max_length = max(len(example["input_ids"]) for example in batch)
    input_ids: list[list[int]] = []
    labels: list[list[int]] = []
    attention_mask: list[list[int]] = []
    for example in batch:
        padding = max_length - len(example["input_ids"])
        input_ids.append(example["input_ids"] + [pad_id] * padding)
        labels.append(example["labels"] + [-100] * padding)
        attention_mask.append([1] * len(example["input_ids"]) + [0] * padding)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
    }


def make_examples(
    rows: list[dict[str, Any]],
    tokenizer,
    task: GSM8K,
    max_length: int,
) -> list[dict[str, list[int]]]:
    formatter = PromptFormatter(tokenizer, task)
    examples: list[dict[str, list[int]]] = []
    skipped = 0

    for row in rows:
        target = task.format_sft_target(row.get("solution", ""), row.get("gold_answer", ""))
        prompt = formatter.prompt_text(str(row["problem"]))
        full = formatter.full_text(str(row["problem"]), target)

        prompt_ids = tokenizer(
            prompt,
            truncation=True,
            max_length=max_length,
            add_special_tokens=True,
        )["input_ids"]
        full_ids = tokenizer(
            full,
            truncation=True,
            max_length=max_length,
            add_special_tokens=True,
        )["input_ids"]
        prefix_length = longest_common_prefix_length(prompt_ids, full_ids)
        labels = [-100] * prefix_length + full_ids[prefix_length:]
        if not any(label != -100 for label in labels):
            skipped += 1
            continue
        examples.append({"input_ids": full_ids, "labels": labels})

    if not examples:
        raise ValueError("All SFT examples were empty or truncated")
    print(f"[SFT examples] kept={len(examples)} skipped={skipped}", flush=True)
    return examples


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    task = GSM8K()
    output_dir = Path(args.output_dir)

    if (output_dir / "adapter_config.json").exists() and not args.force:
        print(f"[skip] existing adapter: {output_dir}", flush=True)
        return

    rows = read_jsonl(args.train_jsonl)
    tokenizer = load_tokenizer(args.model_name, args.trust_remote_code, "right")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch_dtype(args.dtype),
        device_map="auto",
        trust_remote_code=args.trust_remote_code,
    )
    if len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tokenizer))
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[name.strip() for name in args.target_modules.split(",") if name.strip()],
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()

    examples = make_examples(rows, tokenizer, task, args.max_length)
    loader = DataLoader(
        examples,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate(batch, tokenizer.pad_token_id),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    updates_per_epoch = math.ceil(len(loader) / args.grad_accum)
    total_updates = max(1, updates_per_epoch * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        int(total_updates * args.warmup_ratio),
        total_updates,
    )

    device = next(model.parameters()).device
    history: list[dict[str, Any]] = []
    global_step = 0
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        batches = 0
        for step, batch in enumerate(tqdm(loader, desc=f"sft epoch {epoch}"), 1):
            batch = {key: value.to(device) for key, value in batch.items()}
            loss = model(**batch).loss / args.grad_accum
            loss.backward()
            total_loss += float(loss.detach().cpu()) * args.grad_accum
            batches += 1

            if step % args.grad_accum == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % args.logging_steps == 0:
                    print(
                        {
                            "step": global_step,
                            "epoch": epoch,
                            "loss": total_loss / max(1, batches),
                            "lr": scheduler.get_last_lr()[0],
                        },
                        flush=True,
                    )

        epoch_record = {
            "epoch": epoch,
            "train_loss": total_loss / max(1, batches),
            "global_step": global_step,
        }
        history.append(epoch_record)
        print(epoch_record, flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    save_json(
        output_dir / "sft_train_summary.json",
        {
            "dataset": task.name,
            "base_model": args.model_name,
            "train_jsonl": args.train_jsonl,
            "output_dir": str(output_dir),
            "num_rows": len(rows),
            "num_examples": len(examples),
            "epochs": args.epochs,
            "lr": args.lr,
            "history": history,
        },
    )


def build_parser() -> argparse.ArgumentParser:
    train_parser = argparse.ArgumentParser()
    train_parser.add_argument("--model-name", required=True)
    train_parser.add_argument("--train-jsonl", required=True)
    train_parser.add_argument("--output-dir", required=True)
    train_parser.add_argument("--max-length", type=int, default=2048)
    train_parser.add_argument("--epochs", type=int, default=3)
    train_parser.add_argument("--batch-size", type=int, default=1)
    train_parser.add_argument("--grad-accum", type=int, default=16)
    train_parser.add_argument("--lr", type=float, default=2e-5)
    train_parser.add_argument("--weight-decay", type=float, default=0.0)
    train_parser.add_argument("--warmup-ratio", type=float, default=0.03)
    train_parser.add_argument("--max-grad-norm", type=float, default=1.0)
    train_parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    train_parser.add_argument("--trust-remote-code", action="store_true")
    train_parser.add_argument("--lora-r", type=int, default=16)
    train_parser.add_argument("--lora-alpha", type=int, default=32)
    train_parser.add_argument("--lora-dropout", type=float, default=0.05)
    train_parser.add_argument(
        "--target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    train_parser.add_argument("--gradient-checkpointing", action="store_true")
    train_parser.add_argument("--logging-steps", type=int, default=5)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--force", action="store_true")

    return train_parser


def main() -> None:
    train(build_parser().parse_args())


if __name__ == "__main__":
    main()
