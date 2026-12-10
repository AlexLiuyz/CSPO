#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GSM8K split, rollout generation and hidden-state extraction.

Commands:
  prepare       standardize and split train/dev/test
  generate      generate N responses for support or unlabeled prompts
  extract_mean  extract response-token mean-pooled last-layer states
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset, load_from_disk
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from peft import AutoPeftModelForCausalLM
except Exception:  # pragma: no cover - optional dependency
    AutoPeftModelForCausalLM = None

from gsm8k import HF_CONFIG, HF_SOURCE, GSM8K, PromptFormatter


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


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


def truncate_after_first_gsm8k_answer(text: Any) -> str:
    """Keep only the first answer for completion models that continue with new Q/Problem blocks."""
    s = str(text or "").strip()
    if not s:
        return s

    # The answer appears after ####. Keep through the first answer.
    m = re.search(r"####\s*[-+]?\$?\s*[\d,]+(?:\.\d+)?(?:/\d+)?", s)
    if m:
        return s[:m.end()].strip()

    # Boxed fallback.
    m = re.search(r"Final answer\s*:\s*\\boxed\{[^{}]*\}", s, flags=re.IGNORECASE)
    if m:
        return s[:m.end()].strip()
    m = re.search(r"\\boxed\{[^{}]*\}", s)
    if m:
        return s[:m.end()].strip()

    # Last fallback: stop before a generated new problem.
    return re.split(r"\n\s*(?:Q|Problem)\s*:", s, maxsplit=1)[0].strip()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_hf_split(source: str, config: str, split: str):
    # Offline-friendly: if source is a local save_to_disk directory,
    # load it without contacting the Hugging Face Hub.
    source_path = Path(str(source)).expanduser()
    if source_path.exists():
        dataset = load_from_disk(str(source_path))
        if hasattr(dataset, "keys") and split in dataset:
            return dataset[split]
        return dataset
    return load_dataset(source, config, split=split) if config else load_dataset(source, split=split)


def resolve_dataset_source(args: argparse.Namespace) -> tuple[str, str]:
    source = str(args.dataset_source or HF_SOURCE)
    config = HF_CONFIG if args.dataset_config is None else str(args.dataset_config)
    return source, config


def copy_reused_split(source_root: str | Path, output_root: str | Path) -> None:
    src = Path(source_root) / "existing_split"
    dst = Path(output_root) / "existing_split"
    required = [
        "support_prompts.jsonl",
        "dev.jsonl",
        "unlabeled_prompts.jsonl",
        "test.jsonl",
        "split_manifest.json",
    ]
    missing = [name for name in required if not (src / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Cannot reuse split from {src}; missing: {missing}")
    dst.mkdir(parents=True, exist_ok=True)
    for name in required:
        shutil.copy2(src / name, dst / name)
    print(f"[reuse split] {src} -> {dst}", flush=True)


def cmd_prepare(args: argparse.Namespace) -> None:
    task = GSM8K()
    split_dir = Path(args.output_root) / "existing_split"
    manifest_path = split_dir / "split_manifest.json"

    if args.reuse_split_from:
        if manifest_path.exists() and not args.force:
            print(f"[skip] existing split manifest: {manifest_path}", flush=True)
            return
        copy_reused_split(args.reuse_split_from, args.output_root)
        return

    if manifest_path.exists() and not args.force:
        print(f"[skip] existing split manifest: {manifest_path}", flush=True)
        print(manifest_path.read_text(encoding="utf-8"), flush=True)
        return

    source, config = resolve_dataset_source(args)
    train_raw = load_hf_split(source, config, "train")
    test_raw = load_hf_split(source, config, "test")

    train_rows = [task.standardize_row(dict(row), "train", i) for i, row in enumerate(train_raw)]
    test_rows = [task.standardize_row(dict(row), "test", i) for i, row in enumerate(test_raw)]

    rng = random.Random(args.seed)
    rng.shuffle(train_rows)

    if args.num_total_prompts > 0:
        train_rows = train_rows[: args.num_total_prompts]
    if args.max_test_prompts > 0:
        test_rows = test_rows[: args.max_test_prompts]

    required = args.support_num + args.dev_num
    if len(train_rows) < required:
        raise ValueError(
            f"Training split has {len(train_rows)} rows, but support_num + dev_num = {required}"
        )

    support = train_rows[: args.support_num]
    dev = train_rows[args.support_num : args.support_num + args.dev_num]
    unlabeled = train_rows[args.support_num + args.dev_num :]
    if args.unlabeled_num > 0:
        unlabeled = unlabeled[: args.unlabeled_num]

    split_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(split_dir / "support_prompts.jsonl", support)
    write_jsonl(split_dir / "dev.jsonl", dev)
    write_jsonl(split_dir / "unlabeled_prompts.jsonl", unlabeled)
    write_jsonl(split_dir / "test.jsonl", test_rows)

    id_sets = {
        "support": {row["prompt_id"] for row in support},
        "dev": {row["prompt_id"] for row in dev},
        "unlabeled": {row["prompt_id"] for row in unlabeled},
        "test": {row["prompt_id"] for row in test_rows},
    }
    if id_sets["support"] & id_sets["dev"] or id_sets["support"] & id_sets["unlabeled"] or id_sets["dev"] & id_sets["unlabeled"]:
        raise RuntimeError("Train-derived splits overlap")

    manifest = {
        "dataset": task.name,
        "dataset_source": source,
        "dataset_config": config,
        "seed": args.seed,
        "support_num": len(support),
        "dev_num": len(dev),
        "unlabeled_num": len(unlabeled),
        "test_num": len(test_rows),
        "num_rollouts": args.num_rollouts,
        "expected_support_rollouts": len(support) * args.num_rollouts,
        "expected_unlabeled_rollouts": len(unlabeled) * args.num_rollouts,
        "files": {},
    }
    for name in ("support_prompts.jsonl", "dev.jsonl", "unlabeled_prompts.jsonl", "test.jsonl"):
        manifest["files"][name] = {
            "sha256": file_sha256(split_dir / name),
            "rows": sum(1 for _ in (split_dir / name).open("r", encoding="utf-8")),
        }
    save_json(manifest_path, manifest)
    save_json(split_dir / "prepare_summary.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


def load_tokenizer_model(
    model_name: str,
    dtype: str,
    trust_remote_code: bool,
    attn_impl: str | None,
):
    model_path = Path(model_name)
    is_peft_adapter = model_path.is_dir() and (model_path / "adapter_config.json").is_file()

    tokenizer_source = model_name
    if is_peft_adapter:
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        except Exception:
            cfg = json.loads((model_path / "adapter_config.json").read_text(encoding="utf-8"))
            tokenizer_source = cfg.get("base_model_name_or_path", model_name)
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, trust_remote_code=trust_remote_code)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)

    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})
        else:
            tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[dtype]
    kwargs: dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "device_map": "auto",
        "trust_remote_code": trust_remote_code,
    }
    if attn_impl:
        kwargs["attn_implementation"] = attn_impl

    if is_peft_adapter:
        if AutoPeftModelForCausalLM is None:
            raise ImportError(f"{model_name} looks like a PEFT adapter, but peft is not installed.")
        print(f"[load] loading PEFT adapter model: {model_name}", flush=True)
        model = AutoPeftModelForCausalLM.from_pretrained(model_name, **kwargs)
    else:
        print(f"[load] loading full causal LM: {model_name}", flush=True)
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)

    if len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tokenizer))
    model.eval()
    return tokenizer, model


@torch.no_grad()
def generate_batch(tokenizer, model, formatter: PromptFormatter, problems: list[str], args: argparse.Namespace) -> list[str]:
    tokenizer.padding_side = "left"
    prompts = [formatter.prompt_text(problem) for problem in problems]
    encoded = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=args.max_input_length,
    )
    input_width = int(encoded["input_ids"].shape[1])
    device = next(model.parameters()).device
    encoded = {key: value.to(device) for key, value in encoded.items()}

    do_sample = args.temperature > 0
    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        generation_kwargs.update(
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
        )

    generated = model.generate(**encoded, **generation_kwargs)
    return [
        tokenizer.decode(generated[i, input_width:], skip_special_tokens=True).strip()
        for i in range(generated.shape[0])
    ]



def validate_rollout_shard(
    shard_path: str | Path,
    expected_prompts: list[dict[str, Any]],
    num_rollouts: int,
) -> tuple[bool, str]:
    """Return whether a shard contains exactly num_rollouts rows per expected prompt.

    This is used to safely resume generation after preemption. A half-written shard
    must not be treated as complete just because the .jsonl file exists.
    """
    shard_path = Path(shard_path)
    if not shard_path.is_file():
        return False, "missing shard file"

    expected_ids = [str(row["prompt_id"]) for row in expected_prompts]
    expected_set = set(expected_ids)
    rollout_ids_by_prompt: dict[str, set[int]] = {pid: set() for pid in expected_ids}
    row_count = 0

    try:
        with shard_path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    return False, f"invalid JSON at line {line_no}"
                row_count += 1
                pid = str(row.get("prompt_id", ""))
                if pid not in expected_set:
                    return False, f"unexpected prompt_id={pid!r} at line {line_no}"
                try:
                    rid = int(row.get("rollout_id"))
                except Exception:
                    return False, f"invalid rollout_id at line {line_no}"
                if not 0 <= rid < num_rollouts:
                    return False, f"rollout_id out of range at line {line_no}: {rid}"
                if rid in rollout_ids_by_prompt[pid]:
                    return False, f"duplicate rollout_id={rid} for prompt_id={pid}"
                rollout_ids_by_prompt[pid].add(rid)
    except OSError as exc:
        return False, f"read error: {exc}"

    expected_rows = len(expected_prompts) * num_rollouts
    if row_count != expected_rows:
        return False, f"row_count={row_count}, expected={expected_rows}"

    expected_rollout_ids = set(range(num_rollouts))
    for pid in expected_ids:
        got = rollout_ids_by_prompt[pid]
        if got != expected_rollout_ids:
            missing = sorted(expected_rollout_ids - got)
            extra = sorted(got - expected_rollout_ids)
            return False, f"prompt_id={pid} missing={missing} extra={extra}"
    return True, "complete"


def merge_shards_strict(
    shard_dir: str | Path,
    output_jsonl: str | Path,
    prompts: list[dict[str, Any]],
    num_rollouts: int,
    shard_prompts: int,
) -> tuple[int, int, int]:
    """Merge only validated complete shards and fail if any expected shard is missing."""
    total = 0
    correct = 0
    complete_shards = 0
    output_jsonl = Path(output_jsonl)
    with output_jsonl.open("w", encoding="utf-8") as out:
        for start in range(0, len(prompts), shard_prompts):
            end = min(len(prompts), start + shard_prompts)
            shard_path = Path(shard_dir) / f"shard_{start:06d}_{end:06d}.jsonl"
            ok, reason = validate_rollout_shard(shard_path, prompts[start:end], num_rollouts)
            if not ok:
                raise RuntimeError(f"Cannot merge incomplete shard {shard_path}: {reason}")
            complete_shards += 1
            with shard_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    total += 1
                    correct += int(bool(row.get("is_correct", False)))
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return total, correct, complete_shards


def cmd_generate(args: argparse.Namespace) -> None:
    task = GSM8K()
    split_dir = Path(args.output_root) / "existing_split"
    prompt_path = split_dir / f"{args.which}_prompts.jsonl"
    output_path = split_dir / f"{args.which}_rollouts.jsonl"
    shard_dir = split_dir / f"{args.which}_rollouts.shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    prompts = read_jsonl(prompt_path)
    if args.max_prompts > 0:
        prompts = prompts[: args.max_prompts]

    tokenizer, model = load_tokenizer_model(
        args.model_name,
        args.dtype,
        args.trust_remote_code,
        args.attn_impl,
    )
    formatter = PromptFormatter(tokenizer, task)

    for start in range(0, len(prompts), args.shard_prompts):
        end = min(len(prompts), start + args.shard_prompts)
        shard_path = shard_dir / f"shard_{start:06d}_{end:06d}.jsonl"
        if shard_path.exists() and not args.force:
            ok, reason = validate_rollout_shard(shard_path, prompts[start:end], args.num_rollouts)
            if ok:
                print(f"[skip complete] {shard_path}", flush=True)
                continue
            backup_path = shard_path.with_suffix(shard_path.suffix + f".incomplete.{int(time.time())}")
            print(f"[resume] incomplete shard: {shard_path} reason={reason}", flush=True)
            print(f"[resume] renaming incomplete shard to: {backup_path}", flush=True)
            shard_path.rename(backup_path)

        tmp_path = shard_path.with_suffix(shard_path.suffix + ".tmp")
        if tmp_path.exists():
            stale_path = tmp_path.with_suffix(tmp_path.suffix + f".stale.{int(time.time())}")
            print(f"[resume] found stale tmp shard: {tmp_path}; renaming to {stale_path}", flush=True)
            tmp_path.rename(stale_path)

        expanded: list[str] = []
        metadata: list[tuple[dict[str, Any], int]] = []
        for prompt in prompts[start:end]:
            for rollout_id in range(args.num_rollouts):
                expanded.append(str(prompt["problem"]))
                metadata.append((prompt, rollout_id))

        count = 0
        correct = 0
        print(f"[generate] {args.which} prompts {start}:{end}, responses={len(expanded)}", flush=True)
        with tmp_path.open("w", encoding="utf-8") as out:
            for batch_start in tqdm(
                range(0, len(expanded), args.batch_size),
                desc=f"{args.which} {start}-{end}",
            ):
                responses = generate_batch(
                    tokenizer,
                    model,
                    formatter,
                    expanded[batch_start : batch_start + args.batch_size],
                    args,
                )
                for local_index, response in enumerate(responses):
                    prompt, rollout_id = metadata[batch_start + local_index]
                    response = truncate_after_first_gsm8k_answer(response)
                    gold = str(prompt["gold_answer"])
                    prediction = task.extract_prediction(response)
                    is_correct = task.is_correct(prediction, gold)
                    record = {
                        "id": f"{prompt['prompt_id']}_r{rollout_id}",
                        "prompt_id": prompt["prompt_id"],
                        "rollout_id": rollout_id,
                        "dataset": task.name,
                        "split_source": prompt.get("split", "train"),
                        "problem": prompt["problem"],
                        "response": response,
                        "solution": prompt["solution"],
                        "gold_answer": gold,
                        "pred_answer": prediction,
                        "is_correct": bool(is_correct),
                        "model_name": args.model_name,
                    }
                    if "source_index" in prompt:
                        record["source_index"] = prompt["source_index"]
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    count += 1
                    correct += int(is_correct)
                out.flush()
        ok, reason = validate_rollout_shard(tmp_path, prompts[start:end], args.num_rollouts)
        if not ok:
            raise RuntimeError(f"Generated shard failed validation: {tmp_path}: {reason}")
        os.replace(tmp_path, shard_path)
        print(f"[saved] {shard_path} rows={count} acc={correct / max(1, count):.4f}", flush=True)

    total, correct, complete_shards = merge_shards_strict(
        shard_dir,
        output_path,
        prompts,
        args.num_rollouts,
        args.shard_prompts,
    )
    summary = {
        "dataset": task.name,
        "model_name": args.model_name,
        "which": args.which,
        "prompts": len(prompts),
        "num_rollouts": args.num_rollouts,
        "rows": total,
        "correct": correct,
        "rollout_accuracy": correct / max(1, total),
        "complete_shards": complete_shards,
        "output_file": str(output_path),
        "shard_dir": str(shard_dir),
    }
    save_json(split_dir / f"{args.which}_rollouts_summary.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def longest_common_prefix_length(a: list[int], b: list[int]) -> int:
    length = 0
    for x, y in zip(a, b):
        if x != y:
            break
        length += 1
    return length


@torch.no_grad()
def cmd_extract_mean(args: argparse.Namespace) -> None:
    task = GSM8K()
    rollout_path = Path(args.rollouts_jsonl)
    output_path = Path(args.output_pt)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shard_dir = Path(str(output_path) + ".shards")
    shard_dir.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(rollout_path)
    tokenizer, model = load_tokenizer_model(
        args.model_name,
        args.dtype,
        args.trust_remote_code,
        args.attn_impl,
    )
    tokenizer.padding_side = "right"
    formatter = PromptFormatter(tokenizer, task)
    device = next(model.parameters()).device

    shard_files: list[Path] = []
    for start in range(0, len(rows), args.shard_size):
        end = min(len(rows), start + args.shard_size)
        shard_file = shard_dir / f"shard_{start:08d}_{end:08d}.pt"
        shard_files.append(shard_file)
        if shard_file.exists() and not args.force:
            print(f"[skip] {shard_file}", flush=True)
            continue

        embeddings: list[torch.Tensor] = []
        shard_rows = rows[start:end]
        for batch_start in tqdm(
            range(0, len(shard_rows), args.batch_size),
            desc=f"extract {start}-{end}",
        ):
            batch = shard_rows[batch_start : batch_start + args.batch_size]
            prompt_texts = [formatter.prompt_text(str(row["problem"])) for row in batch]
            full_texts = [
                formatter.full_text(str(row["problem"]), str(row["response"]))
                for row in batch
            ]

            prefix_lengths: list[int] = []
            for prompt_text, full_text in zip(prompt_texts, full_texts):
                prompt_ids = tokenizer(
                    prompt_text,
                    truncation=True,
                    max_length=args.max_length,
                    add_special_tokens=True,
                )["input_ids"]
                full_ids = tokenizer(
                    full_text,
                    truncation=True,
                    max_length=args.max_length,
                    add_special_tokens=True,
                )["input_ids"]
                prefix_lengths.append(longest_common_prefix_length(prompt_ids, full_ids))

            encoded = tokenizer(
                full_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=args.max_length,
                add_special_tokens=True,
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            output = model(
                **encoded,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
            hidden = output.hidden_states[-1]
            attention = encoded["attention_mask"]

            for i in range(hidden.shape[0]):
                sequence_length = int(attention[i].sum().item())
                low = min(prefix_lengths[i], max(0, sequence_length - 1))
                high = sequence_length
                # Drop a trailing EOS/EOT token when possible.
                if high - low > 1:
                    final_id = int(encoded["input_ids"][i, high - 1].item())
                    if final_id in set(tokenizer.all_special_ids):
                        high -= 1
                if high <= low:
                    low = max(0, sequence_length - 1)
                    high = sequence_length
                embeddings.append(hidden[i, low:high].float().mean(dim=0).cpu())

            del output, hidden, attention, encoded
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        tensor = torch.stack(embeddings, dim=0)
        if args.save_dtype == "float16":
            tensor = tensor.to(torch.float16)
        torch.save(tensor, shard_file)
        print(f"[saved] {shard_file} shape={tuple(tensor.shape)}", flush=True)

    pieces = [torch.load(path, map_location="cpu").float() for path in shard_files]
    final = torch.cat(pieces, dim=0)
    if final.shape[0] != len(rows):
        raise RuntimeError(f"Hidden-state row mismatch: {final.shape[0]} != {len(rows)}")
    if args.save_dtype == "float16":
        final = final.to(torch.float16)
    torch.save(final, output_path)

    summary = {
        "dataset": task.name,
        "model_name": args.model_name,
        "rollouts_jsonl": str(rollout_path),
        "output_pt": str(output_path),
        "num_rows": len(rows),
        "shape": list(final.shape),
        "pooling": "response_token_mean",
    }
    save_json(output_path.with_suffix(output_path.suffix + ".summary.json"), summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--dataset-source", default=None)
    prepare.add_argument("--dataset-config", default=None)
    prepare.add_argument("--output-root", required=True)
    prepare.add_argument("--support-num", type=int, default=600)
    prepare.add_argument("--dev-num", type=int, default=500)
    prepare.add_argument("--unlabeled-num", type=int, default=-1)
    prepare.add_argument("--num-total-prompts", type=int, default=-1)
    prepare.add_argument("--max-test-prompts", type=int, default=-1)
    prepare.add_argument("--num-rollouts", type=int, default=16)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--reuse-split-from", default="")
    prepare.add_argument("--force", action="store_true")

    generate = subparsers.add_parser("generate")
    generate.add_argument("--output-root", required=True)
    generate.add_argument("--which", choices=["support", "unlabeled"], required=True)
    generate.add_argument("--model-name", required=True)
    generate.add_argument("--num-rollouts", type=int, default=16)
    generate.add_argument("--max-prompts", type=int, default=-1)
    generate.add_argument("--shard-prompts", type=int, default=64)
    generate.add_argument("--batch-size", type=int, default=4)
    generate.add_argument("--max-input-length", type=int, default=1024)
    generate.add_argument("--max-new-tokens", type=int, default=512)
    generate.add_argument("--temperature", type=float, default=1.0)
    generate.add_argument("--top-p", type=float, default=0.95)
    generate.add_argument("--top-k", type=int, default=50)
    generate.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    generate.add_argument("--attn-impl", default=None)
    generate.add_argument("--trust-remote-code", action="store_true")
    generate.add_argument("--force", action="store_true")

    extract = subparsers.add_parser("extract_mean")
    extract.add_argument("--rollouts-jsonl", required=True)
    extract.add_argument("--output-pt", required=True)
    extract.add_argument("--model-name", required=True)
    extract.add_argument("--batch-size", type=int, default=2)
    extract.add_argument("--shard-size", type=int, default=512)
    extract.add_argument("--max-length", type=int, default=2048)
    extract.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    extract.add_argument("--save-dtype", choices=["float16", "float32"], default="float16")
    extract.add_argument("--attn-impl", default=None)
    extract.add_argument("--trust-remote-code", action="store_true")
    extract.add_argument("--force", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "prepare":
        cmd_prepare(args)
    elif args.command == "generate":
        cmd_generate(args)
    elif args.command == "extract_mean":
        cmd_extract_mean(args)
    else:  # pragma: no cover
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
