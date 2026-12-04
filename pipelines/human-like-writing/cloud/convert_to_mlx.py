"""Bring a cloud-trained (PyTorch/PEFT) v7 LoRA adapter back to the Mac as
something mlx_lm can run.

IMPORTANT, found while preparing this pipeline (2026-10-01): there is no
mature, native PEFT-LoRA -> MLX-LoRA adapter converter (PEFT's lora_A/lora_B
are transposed relative to MLX's lora_a/lora_b, and interop is experimental/
unmerged upstream as of this writing). Do NOT try to load the raw PEFT
adapter.safetensors directly in mlx_lm -- it will silently produce garbage
or fail to load.

The reliable path instead avoids the adapter-format mismatch entirely:
  1. On the pod: fuse the LoRA adapter into the full-precision base model
     (standard PEFT merge -- well-supported, not experimental).
  2. On the pod or locally: convert the fused full model to MLX with
     `mlx_lm.convert`, the same tool that originally produced ./qwen27b-mlx
     from a HF checkpoint. This produces a full standalone MLX model, not
     an adapter -- it will NOT be interchangeable with adapters_v6_ckpt750/
     etc. (those are LoRA deltas on top of ./qwen27b-mlx; this is a whole
     fused model). Treat it as its own artifact: "qwen27b-mlx-v7-fused".

Run step 1 ON THE POD (needs the unfused base + PEFT + the trained adapter).
Run step 2 either on the pod (faster, avoids re-downloading ~50GB fused
weights to the Mac first) or locally once the fused HF checkpoint is
downloaded -- mlx_lm.convert itself runs fine on the Mac, it just needs
the input HF checkpoint present.
"""
import argparse
import subprocess
import sys
from pathlib import Path


def cmd_fuse(args):
    """Step 1 (run on the pod): merge the trained LoRA adapter into the base
    model's full-precision weights, writing a standalone HF checkpoint."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch

    print(f"Loading base model {args.base_model} (full precision, not 4-bit -- "
          f"merging needs unquantized weights)...")
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)

    print(f"Loading adapter from {args.adapter_dir} and merging...")
    model = PeftModel.from_pretrained(base, args.adapter_dir)
    merged = model.merge_and_unload()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))
    print(f"Fused HF checkpoint written to {out_dir}")
    print("Next: either run `convert-to-mlx` here on the pod, or rsync this "
          "directory down to the Mac and run it there.")


def cmd_convert_to_mlx(args):
    """Step 2: HF checkpoint -> MLX, quantized to match our local base model
    (4-bit, group-size 64, matching ./qwen27b-mlx's config.json so the two
    are comparable in the eval harness)."""
    cmd = [
        "mlx_lm.convert",  # `python -m mlx_lm.convert` is deprecated; this console
                           # script entry point is the current documented form
        "--hf-path", args.fused_dir,
        "--mlx-path", args.out_dir,
        "-q",
        "--q-bits", "4",
        "--q-group-size", "64",
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"MLX model written to {args.out_dir}")
    print("This is a FULL model, not an adapter -- point eval_checkpoint.py's "
          "MODEL_PATH at it directly with adapter_path=None, not at adapter_path=.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fuse = sub.add_parser("fuse", help="Step 1 (on pod): merge PEFT adapter into base weights")
    p_fuse.add_argument("--base-model", default="Qwen/Qwen3.8-27B",
                         help="MUST match the base model actually used for training "
                              "(train_v7_plain.py's --base-model, default Qwen/Qwen3.8-27B "
                              "as of 2026-10-02 -- NOT the unsloth-bnb-4bit checkpoint, "
                              "which this defaulted to before and would silently fuse "
                              "the adapter onto the wrong weights)")
    p_fuse.add_argument("--adapter-dir", required=True, help="adapters_v7_cloud/final_adapter")
    p_fuse.add_argument("--out-dir", required=True, help="e.g. qwen27b-v7-fused-hf")
    p_fuse.set_defaults(func=cmd_fuse)

    p_conv = sub.add_parser("convert-to-mlx", help="Step 2: fused HF checkpoint -> MLX")
    p_conv.add_argument("--fused-dir", required=True)
    p_conv.add_argument("--out-dir", required=True, help="e.g. qwen27b-mlx-v7-fused")
    p_conv.set_defaults(func=cmd_convert_to_mlx)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
