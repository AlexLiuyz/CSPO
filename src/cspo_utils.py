#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared I/O, seeding and model-loading helpers."""

import json
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_hidden(path):
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, torch.Tensor):
        return obj.float()
    if isinstance(obj, dict):
        for k in ["hidden", "h", "points", "embeddings", "last_hidden"]:
            if k in obj and isinstance(obj[k], torch.Tensor):
                return obj[k].float()
    raise ValueError(f"Cannot load hidden tensor from {path}")


def load_tokenizer_model(model_name, dtype="bfloat16", trust_remote_code=True,
                         attn_impl=None, for_training=False):
    from transformers import AutoTokenizer, AutoModelForCausalLM

    if dtype == "float16":
        torch_dtype = torch.float16
    elif dtype == "float32":
        torch_dtype = torch.float32
    else:
        torch_dtype = torch.bfloat16

    path = Path(model_name)
    is_adapter = path.exists() and (path / "adapter_config.json").exists()

    if is_adapter:
        from peft import AutoPeftModelForCausalLM
        try:
            tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        except Exception:
            cfg = json.load(open(path / "adapter_config.json", "r"))
            tok = AutoTokenizer.from_pretrained(cfg["base_model_name_or_path"], trust_remote_code=trust_remote_code)
        kwargs = dict(
            torch_dtype=torch_dtype,
            device_map="auto",
            trust_remote_code=trust_remote_code,
            is_trainable=for_training,
        )
        if attn_impl:
            kwargs["attn_implementation"] = attn_impl
        model = AutoPeftModelForCausalLM.from_pretrained(model_name, **kwargs)
    else:
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=trust_remote_code)
        kwargs = dict(
            torch_dtype=torch_dtype,
            device_map="auto",
            trust_remote_code=trust_remote_code,
        )
        if attn_impl:
            kwargs["attn_implementation"] = attn_impl
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok, model, is_adapter
