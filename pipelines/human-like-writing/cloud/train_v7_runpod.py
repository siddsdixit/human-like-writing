"""v7 LoRA fine-tune on a rented GPU (RunPod A100/H100 80GB), PyTorch + Unsloth,
4,096-token sequences -- the long-context run blocked locally by the open MLX
Metal bug (ml-explore/mlx-lm#1206) on this Mac's qwen3_5 backward pass.

Run this ON THE POD, not locally. See cloud/README.md for the launch sequence.

Usage:
  python3 train_v7_runpod.py \
    --data-dir mlx_data_v7 \
    --out-dir adapters_v7_cloud \
    --max-seq-length 4096 \
    --iters 2000

Mirrors v6's validated hyperparameters (lora_config_v7.yaml): adamw, rank 16 /
scale 32 (unsloth: lora_alpha = rank*2 = 32), cosine decay 1e-4 -> 1e-5 with
100-step warmup, mask_prompt (train_on_responses_only), save every 250 steps.
"""
import argparse
import json
from pathlib import Path


def load_chat_jsonl(path: Path):
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="unsloth/Qwen3.8-27B-unsloth-bnb-4bit")
    parser.add_argument("--data-dir", required=True, help="Dir with train.jsonl / valid.jsonl "
                                                            "in {\"messages\": [...]} chat format")
    parser.add_argument("--out-dir", required=True, help="Where to save the LoRA adapter")
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--scale", type=float, default=32.0)  # lora_alpha
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--lr-min", type=float, default=1.0e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=2,
                         help="Higher than local (1) -- A100 80GB has headroom at 4,096 tokens")
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import os
    # Disable torch.compile: on this pod it spawned 32 inductor compile_worker
    # processes and hung with 0% sustained GPU utilization for 8+ minutes with
    # no step completing (load average 300+). Given the training time budget,
    # eager execution (slower per-step, but no unbounded first-call compile
    # tax) is the safer choice.
    os.environ["TORCHDYNAMO_DISABLE"] = "1"
    os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"

    from unsloth import FastLanguageModel, is_bfloat16_supported
    from unsloth.chat_templates import train_on_responses_only
    from trl import SFTTrainer, SFTConfig
    from datasets import Dataset

    print(f"Loading {args.base_model} at max_seq_length={args.max_seq_length}...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=True,
        dtype=None,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.rank,
        lora_alpha=args.scale,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                         "gate_proj", "up_proj", "down_proj"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    data_dir = Path(args.data_dir)
    train_records = load_chat_jsonl(data_dir / "train.jsonl")
    valid_records = load_chat_jsonl(data_dir / "valid.jsonl")
    print(f"train: {len(train_records)}, valid: {len(valid_records)}")

    def to_text(rec):
        return tokenizer.apply_chat_template(rec["messages"], tokenize=False, add_generation_prompt=False)

    train_ds = Dataset.from_dict({"text": [to_text(r) for r in train_records]})
    valid_ds = Dataset.from_dict({"text": [to_text(r) for r in valid_records]})

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sft_config = SFTConfig(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.iters,
        learning_rate=args.lr,
        # Matches lora_config_v7.yaml's cosine_decay(lr, iters, lr_min) + warmup:
        # Transformers' built-in cosine_with_min_lr handles the warmup internally
        # via warmup_steps, and decays to min_lr_rate*lr (not a hand-rolled LambdaLR,
        # which would need to be threaded through the optimizer SFTTrainer builds
        # internally -- passing optimizers=(opt, sched) to the constructor would
        # work too, but needs the optimizer built first; this is simpler and
        # equally exact).
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr_rate": args.lr_min / args.lr},
        warmup_steps=args.warmup_steps,
        optim="adamw_8bit",
        logging_steps=10,
        save_steps=args.save_every,
        eval_steps=args.eval_every,
        eval_strategy="steps",
        save_strategy="steps",
        max_seq_length=args.max_seq_length,
        seed=args.seed,
        bf16=is_bfloat16_supported(),
        fp16=not is_bfloat16_supported(),
        dataset_text_field="text",
        report_to=[],
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        args=sft_config,
    )

    # Mask the prompt (train_on_responses_only) -- same as mask_prompt: true
    # locally. Qwen chat template uses "<|im_start|>assistant\n" as the
    # response marker.
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    print(f"Starting training: {args.iters} steps, batch {args.batch_size} x grad_accum {args.grad_accum} "
          f"= {args.batch_size * args.grad_accum} effective batch size")
    trainer.train()

    model.save_pretrained(str(out_dir / "final_adapter"))
    tokenizer.save_pretrained(str(out_dir / "final_adapter"))
    print(f"Done. Adapter saved to {out_dir / 'final_adapter'}")
    print("Next: run cloud/convert_to_mlx.py to bring this back to the Mac as an MLX adapter.")


if __name__ == "__main__":
    main()
