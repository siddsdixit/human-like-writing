"""Evaluate saved v8 adapter checkpoints on the fixed v8 unseen suite.

Run only after training has stopped; generation and long-context training share
Metal memory. Each checkpoint is exposed through a temporary adapter directory
that contains its own adapter config plus a symlink named adapters.safetensors.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def prepare_view(adapter_dir: Path, checkpoint: Path, view_root: Path) -> Path:
    tag = checkpoint.stem.replace("_adapters", "")
    view = view_root / tag
    view.mkdir(parents=True, exist_ok=True)
    config = adapter_dir / "adapter_config.json"
    if not config.exists():
        raise FileNotFoundError(f"Missing adapter config: {config}")
    shutil.copy2(config, view / "adapter_config.json")
    link = view / "adapters.safetensors"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(checkpoint.resolve())
    return view


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("adapter_dir", nargs="?", default="adapters_v8_full_epoch")
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--max-tokens", type=int, default=1400)
    parser.add_argument("--include-final", action="store_true")
    args = parser.parse_args()
    adapter_dir = Path(args.adapter_dir)
    checkpoints = sorted(adapter_dir.glob("*_adapters.safetensors"))
    if args.include_final and (adapter_dir / "adapters.safetensors").exists():
        checkpoints.append(adapter_dir / "adapters.safetensors")
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {adapter_dir}")
    view_root = Path("results/v8_checkpoint_views")
    for checkpoint in checkpoints:
        view = prepare_view(adapter_dir, checkpoint, view_root)
        tag = f"v8_{checkpoint.stem.replace('_adapters', '')}"
        cmd = [sys.executable, "evaluate_v8.py", str(view), tag,
               "--limit", str(args.limit), "--max-tokens", str(args.max_tokens)]
        print("Running", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
