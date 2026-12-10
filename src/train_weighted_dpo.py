#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CSPO preference training: weighted DPO + length-normalized chosen-response NLL (paper Eq. 11).

Subcommands:
  precompute  reference log-probabilities of every pair under the SFT-600 policy
  train       continue the SFT-600 LoRA adapter on the weighted pairs, select the
              checkpoint on dev accuracy, then evaluate it on the test set
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from cspo_utils import load_tokenizer_model, read_jsonl, save_json, set_seed
from gsm8k import GSM8K, PromptFormatter


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sequence_logps(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    mask = shift_labels.ne(-100)
    safe_labels = shift_labels.masked_fill(~mask, 0)
    log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
    token_logps = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    return (token_logps * mask).sum(dim=1)


def response_token_count(labels: torch.Tensor) -> torch.Tensor:
    return labels[:, 1:].ne(-100).sum(dim=1).clamp_min(1)


class WeightedPairDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length: int, require_ref: bool):
        self.rows = rows
        self.tokenizer = tokenizer
        self.formatter = PromptFormatter(tokenizer, GSM8K())
        self.max_length = max_length
        self.require_ref = require_ref

    def __len__(self):
        return len(self.rows)

    def encode(self, problem: str, response: str) -> dict[str, torch.Tensor]:
        prompt_text = self.formatter.prompt_text(problem)
        full_text = self.formatter.full_text(problem, response)
        prompt_ids = self.tokenizer(
            prompt_text, truncation=True, max_length=self.max_length, add_special_tokens=True
        )["input_ids"]
        full = self.tokenizer(
            full_text, truncation=True, max_length=self.max_length, add_special_tokens=True
        )
        full_ids = full["input_ids"]
        prefix = 0
        for a, b in zip(prompt_ids, full_ids):
            if a != b:
                break
            prefix += 1
        labels = list(full_ids)
        labels[: min(prefix, len(labels))] = [-100] * min(prefix, len(labels))
        if not any(x != -100 for x in labels):
            raise ValueError("Response was fully truncated")
        return {
            "input_ids": torch.tensor(full_ids, dtype=torch.long),
            "attention_mask": torch.tensor(full["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    def __getitem__(self, index):
        row = self.rows[index]
        item = {
            "chosen": self.encode(str(row["problem"]), str(row["chosen"])),
            "rejected": self.encode(str(row["problem"]), str(row["rejected"])),
            "pair_weight": torch.tensor(float(row.get("pair_weight", 1.0)), dtype=torch.float32),
            "nll_alpha": torch.tensor(float(row.get("nll_alpha", 1.0)), dtype=torch.float32),
        }
        if self.require_ref:
            item["ref_chosen_logp"] = torch.tensor(float(row["ref_chosen_logp"]), dtype=torch.float32)
            item["ref_rejected_logp"] = torch.tensor(float(row["ref_rejected_logp"]), dtype=torch.float32)
        return item


def collator(tokenizer, require_ref: bool):
    def pad(items):
        max_len = max(x["input_ids"].shape[0] for x in items)
        result = {}
        for key in ["input_ids", "attention_mask", "labels"]:
            values = []
            for item in items:
                value = item[key]
                pad_len = max_len - value.shape[0]
                pad_value = -100 if key == "labels" else (0 if key == "attention_mask" else tokenizer.pad_token_id)
                values.append(torch.cat([value, torch.full((pad_len,), pad_value, dtype=value.dtype)]))
            result[key] = torch.stack(values)
        return result

    def apply(features):
        batch = {
            "chosen": pad([x["chosen"] for x in features]),
            "rejected": pad([x["rejected"] for x in features]),
            "pair_weight": torch.stack([x["pair_weight"] for x in features]),
            "nll_alpha": torch.stack([x["nll_alpha"] for x in features]),
        }
        if require_ref:
            batch["ref_chosen_logp"] = torch.stack([x["ref_chosen_logp"] for x in features])
            batch["ref_rejected_logp"] = torch.stack([x["ref_rejected_logp"] for x in features])
        return batch
    return apply


def model_logps(model, batch):
    output = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        use_cache=False,
    )
    return sequence_logps(output.logits, batch["labels"])


@torch.no_grad()
def evaluate_greedy(model, tokenizer, eval_jsonl, output_dir,
                    batch_size, max_input_length, max_new_tokens, max_samples=-1):
    task = GSM8K()
    formatter = PromptFormatter(tokenizer, task)
    rows = read_jsonl(eval_jsonl)
    if max_samples > 0:
        rows = rows[:max_samples]
    old_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    model.eval()
    device = next(model.parameters()).device
    results = []
    correct = 0
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        prompts = [formatter.prompt_text(str(row["problem"])) for row in batch]
        encoded = tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True,
            max_length=max_input_length
        )
        width = encoded["input_ids"].shape[1]
        encoded = {k: v.to(device) for k, v in encoded.items()}
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        for i, row in enumerate(batch):
            text = tokenizer.decode(generated[i, width:], skip_special_tokens=True).strip()
            pred = task.extract_prediction(text)
            gold = str(row.get("gold_answer") or task.extract_gold(row.get("solution", "")))
            ok = task.is_correct(pred, gold)
            correct += int(ok)
            results.append({
                "id": row.get("id", row.get("prompt_id")),
                "prompt_id": row.get("prompt_id", row.get("id")),
                "problem": row["problem"],
                "prediction": text,
                "pred_answer": pred,
                "gold_answer": gold,
                "is_correct": bool(ok),
            })
        print(f"[eval] {len(results)}/{len(rows)} acc={correct/max(1,len(results)):.4f}", flush=True)
    tokenizer.padding_side = old_side
    summary = {
        "num_eval": len(results),
        "num_correct": correct,
        "accuracy": correct / max(1, len(results)),
        "eval_jsonl": str(eval_jsonl),
    }
    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        write_jsonl(out / "eval_results.jsonl", results)
        save_json(out / "eval_summary.json", summary)
    return summary


def precompute(args):
    set_seed(args.seed)
    rows = read_jsonl(args.pairs_jsonl)
    tokenizer, model, _ = load_tokenizer_model(
        args.model_name, dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        attn_impl=args.attn_impl, for_training=False,
    )
    tokenizer.padding_side = "right"
    dataset = WeightedPairDataset(rows, tokenizer, args.max_length, require_ref=False)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=collator(tokenizer, False)
    )
    device = next(model.parameters()).device
    model.eval()
    output_rows = []
    ptr = 0
    with torch.no_grad():
        for batch in loader:
            chosen = {k: v.to(device) for k, v in batch["chosen"].items()}
            rejected = {k: v.to(device) for k, v in batch["rejected"].items()}
            c = model_logps(model, chosen).detach().cpu().float().tolist()
            r = model_logps(model, rejected).detach().cpu().float().tolist()
            for j in range(len(c)):
                row = dict(rows[ptr])
                row["ref_chosen_logp"] = float(c[j])
                row["ref_rejected_logp"] = float(r[j])
                row["ref_logp_margin"] = float(c[j] - r[j])
                output_rows.append(row)
                ptr += 1
            print(f"[ref] {ptr}/{len(rows)}", flush=True)
    out = Path(args.output_jsonl)
    write_jsonl(out, output_rows)
    save_json(out.with_suffix(".summary.json"), {
        "model_name": args.model_name,
        "num_pairs": len(output_rows),
        "input": args.pairs_jsonl,
        "output": str(out),
    })


def train(args):
    set_seed(args.seed)
    rows = read_jsonl(args.pairs_jsonl)
    if not rows or "ref_chosen_logp" not in rows[0]:
        raise ValueError("Reference log-probabilities are missing")
    tokenizer, model, is_adapter = load_tokenizer_model(
        args.model_name, dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        attn_impl=args.attn_impl, for_training=True,
    )
    if not is_adapter:
        raise ValueError(f"--model-name must be the SFT-600 LoRA adapter directory: {args.model_name}")
    tokenizer.padding_side = "right"
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        if hasattr(model, "config"):
            model.config.use_cache = False

    dataset = WeightedPairDataset(rows, tokenizer, args.max_length, require_ref=True)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        collate_fn=collator(tokenizer, True), drop_last=False
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    updates_per_epoch = math.ceil(len(loader) / max(1, args.grad_accum))
    total_steps = max(1, updates_per_epoch * args.epochs)
    from transformers import get_scheduler
    scheduler = get_scheduler(
        args.scheduler, optimizer=optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    best_dir = out / "best_val_model"
    device = next(model.parameters()).device
    best_acc = -1.0
    best_epoch = None
    wait = 0
    global_step = 0
    history = []
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        metrics = defaultdict_list()
        for batch_index, batch in enumerate(loader, 1):
            chosen = {k: v.to(device) for k, v in batch["chosen"].items()}
            rejected = {k: v.to(device) for k, v in batch["rejected"].items()}
            ref_c = batch["ref_chosen_logp"].to(device)
            ref_r = batch["ref_rejected_logp"].to(device)
            weights = batch["pair_weight"].to(device)
            row_alpha = batch["nll_alpha"].to(device)

            pi_c = model_logps(model, chosen)
            pi_r = model_logps(model, rejected)
            logits = args.beta * ((pi_c - pi_r) - (ref_c - ref_r))
            dpo_each = -torch.nn.functional.logsigmoid(logits)
            lengths = response_token_count(chosen["labels"]).to(pi_c.dtype)
            nll_each = -pi_c / lengths
            total_each = weights * (dpo_each + row_alpha * nll_each)
            loss = total_each.mean()
            (loss / max(1, args.grad_accum)).backward()

            metrics["loss"].append(float(loss.detach().cpu()))
            metrics["weighted_dpo"].append(float((weights * dpo_each).mean().detach().cpu()))
            metrics["weighted_nll"].append(float((weights * row_alpha * nll_each).mean().detach().cpu()))
            metrics["weight"].append(float(weights.mean().detach().cpu()))
            metrics["pref_acc"].append(float((logits > 0).float().mean().detach().cpu()))

            update = batch_index % max(1, args.grad_accum) == 0 or batch_index == len(loader)
            if update:
                torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if global_step % args.logging_steps == 0:
                    print({
                        "step": global_step,
                        "epoch": epoch,
                        "loss": metrics["loss"][-1],
                        "weighted_dpo": metrics["weighted_dpo"][-1],
                        "weighted_nll": metrics["weighted_nll"][-1],
                        "pref_acc": metrics["pref_acc"][-1],
                        "lr": scheduler.get_last_lr()[0],
                    }, flush=True)

        epoch_record = {"epoch": epoch, "global_step": global_step}
        for name, values in metrics.items():
            epoch_record[name] = float(np.mean(values)) if values else None

        val = evaluate_greedy(
            model, tokenizer, args.val_jsonl,
            Path(args.val_output_dir) / f"epoch_{epoch}",
            args.eval_batch_size, args.max_input_length, args.max_new_tokens,
            args.val_num_examples,
        )
        epoch_record["val_accuracy"] = val["accuracy"]
        history.append(epoch_record)
        print(json.dumps(epoch_record, ensure_ascii=False), flush=True)

        if val["accuracy"] > best_acc + args.early_stopping_min_delta:
            best_acc = val["accuracy"]
            best_epoch = epoch
            wait = 0
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            save_json(out / "best_val_summary.json", {
                "best_epoch": best_epoch,
                "best_accuracy": best_acc,
                "best_model_dir": str(best_dir),
            })
        else:
            wait += 1
        if args.early_stopping_patience > 0 and wait >= args.early_stopping_patience:
            print(f"[early-stop] epoch={epoch} best_epoch={best_epoch} best_acc={best_acc:.4f}", flush=True)
            break

    model.save_pretrained(out)
    tokenizer.save_pretrained(out)

    final_model_dir = best_dir if best_epoch is not None else out
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    tokenizer, model, _ = load_tokenizer_model(
        str(final_model_dir), dtype=args.dtype,
        trust_remote_code=args.trust_remote_code,
        attn_impl=args.attn_impl, for_training=False,
    )
    final_eval = evaluate_greedy(
        model, tokenizer, args.test_jsonl,
        args.final_eval_output_dir, args.eval_batch_size,
        args.max_input_length, args.max_new_tokens, -1,
    )
    summary = {
        "method": "cspo",
        "model_name": args.model_name,
        "pairs_jsonl": args.pairs_jsonl,
        "num_pairs": len(rows),
        "beta": args.beta,
        "nll_alpha": sorted({float(r.get("nll_alpha", 1.0)) for r in rows}),
        "lr": args.lr,
        "epochs_requested": args.epochs,
        "best_val_epoch": best_epoch,
        "best_val_accuracy": best_acc if best_epoch is not None else None,
        "best_model_dir": str(final_model_dir),
        "history": history,
        "final_eval": final_eval,
    }
    save_json(out / "train_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


class defaultdict_list(dict):
    def __missing__(self, key):
        value = []
        self[key] = value
        return value


def parser():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model-name", required=True)
    common.add_argument("--pairs-jsonl", required=True)
    common.add_argument("--max-length", type=int, default=2048)
    common.add_argument("--batch-size", type=int, default=1)
    common.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="float16")
    common.add_argument("--attn-impl", default=None)
    common.add_argument("--trust-remote-code", action="store_true")
    common.add_argument("--seed", type=int, default=44)

    p = sub.add_parser("precompute", parents=[common])
    p.add_argument("--output-jsonl", required=True)

    p = sub.add_parser("train", parents=[common])
    p.add_argument("--output-dir", required=True)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--scheduler", choices=["linear", "cosine", "constant", "constant_with_warmup"], default="cosine")
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--logging-steps", type=int, default=5)
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--val-jsonl", required=True)
    p.add_argument("--test-jsonl", required=True)
    p.add_argument("--val-output-dir", required=True)
    p.add_argument("--final-eval-output-dir", required=True)
    p.add_argument("--val-num-examples", type=int, default=773)
    p.add_argument("--eval-batch-size", type=int, default=2)
    p.add_argument("--max-input-length", type=int, default=1536)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--early-stopping-patience", type=int, default=5)
    p.add_argument("--early-stopping-min-delta", type=float, default=0.0)

    return ap


def main():
    args = parser().parse_args()
    if args.command == "precompute":
        precompute(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
