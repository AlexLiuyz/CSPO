#!/usr/bin/env python3
"""Point a copied PEFT adapter at a local base-model directory."""
from __future__ import annotations
import argparse, json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter-dir', required=True)
    ap.add_argument('--base-model', required=True)
    ap.add_argument('--recursive', action='store_true')
    args = ap.parse_args()
    root = Path(args.adapter_dir)
    files = list(root.rglob('adapter_config.json')) if args.recursive else [root/'adapter_config.json']
    found = 0
    for path in files:
        if not path.is_file():
            continue
        obj = json.loads(path.read_text(encoding='utf-8'))
        old = obj.get('base_model_name_or_path')
        obj['base_model_name_or_path'] = str(Path(args.base_model).expanduser())
        path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(f'[patch_adapter_base] {path}: {old!r} -> {obj["base_model_name_or_path"]!r}')
        found += 1
    if found == 0:
        print(f'[patch_adapter_base] no adapter_config.json under {root}')


if __name__ == '__main__':
    main()
