"""v7 LoRA fine-tune, plain transformers + peft + bitsandbytes (NOT Unsloth).

Switched away from Unsloth's FastLanguageModel after it repeatedly triggered
torch._inductor compile_worker processes (up to 32) that hung with 0% GPU
utilization and CPU load average 300+ for minutes with no step completing,
on this pod's torch 2.5.1+cu124 / driver 550.54.15 (CUDA 12.4) stack --
even with TORCHDYNAMO_DISABLE=1 and UNSLOTH_COMPILE_DISABLE=1 set. Root
cause not fully isolated (not a system OOM -- 914GB RAM was free); safer
under time pressure to use the plain, well-trodden HF stack instead of
keep debugging Unsloth's internal patching.

Slower per-step than Unsloth would be (no custom Triton kernels), but
every piece here (BitsAndBytesConfig 4-bit load, peft LoraConfig,
transformers Trainer) is standard and predictable.

Usage:
  python3 train_v7_plain.py --data-dir mlx_data_v7 --out-dir adapters_v7_cloud \
    --max-seq-length 4096 --iters 2000
"""
import argparse
import json
from pathlib import Path


def load_chat_jsonl(path: Path):
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--scale", type=float, default=32.0)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--lr-min", type=float, default=1.0e-5)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=250)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument("--eval-samples", type=int, default=40,
                         help="Cap on eval set size -- full 2,938-example valid "
                              "set at batch 1 took 70+ min per eval pass on "
                              "2026-10-02, derailing the time budget")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--continue-from-adapter", default=None,
                         help="Path to a previously trained LoRA adapter dir "
                              "(e.g. adapters_v7_cloud/checkpoint-500) to load "
                              "as the starting point for a NEW training run with "
                              "its own fresh --iters/LR schedule. This is adapter "
                              "weight continuation, not transformers' "
                              "--resume_from_checkpoint (which replays the exact "
                              "same run/schedule after a crash) -- intentionally "
                              "different: each call to this script gets its own "
                              "complete warmup->peak->decay cosine cycle.")
    args = parser.parse_args()

    import torch
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
        TrainingArguments, Trainer, DataCollatorForLanguageModeling,
        TrainerCallback,
    )
    import sys

    class FlushingLogCallback(TrainerCallback):
        """Writes every log dict (loss, lr, epoch, ...) straight to stdout and
        flushes immediately. Bypasses whatever transformers' own
        Printer/Progress callbacks do or don't do, and bypasses Python's
        default block-buffering when stdout is piped (e.g. through `tee`) --
        both of which left loss invisible in the 2026-10-02 runs even with
        logging_steps set and disable_tqdm=True."""
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs is not None:
                print(f"[step {state.global_step}] {logs}", flush=True)
                sys.stdout.flush()
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from datasets import Dataset

    print(f"Loading tokenizer {args.base_model}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading {args.base_model} in 4-bit (plain transformers, no Unsloth)...", flush=True)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False  # required alongside gradient checkpointing

    if args.continue_from_adapter:
        from peft import PeftModel
        print(f"Loading existing adapter from {args.continue_from_adapter} "
              f"as the starting point (adapter weight continuation, fresh "
              f"schedule)...", flush=True)
        model = PeftModel.from_pretrained(
            model, args.continue_from_adapter, is_trainable=True,
        )
    else:
        lora_config = LoraConfig(
            r=args.rank,
            lora_alpha=args.scale,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                             "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable()

    data_dir = Path(args.data_dir)
    train_records = load_chat_jsonl(data_dir / "train.jsonl")
    valid_records = load_chat_jsonl(data_dir / "valid.jsonl")
    print(f"train: {len(train_records)}, valid: {len(valid_records)}", flush=True)

    IGNORE_INDEX = -100
    # Mask the prompt: tokenize messages[0:2] (system+user) alone to find the
    # split point, then tokenize the full conversation and set prompt-token
    # labels to IGNORE_INDEX -- equivalent to mask_prompt: true / Unsloth's
    # train_on_responses_only, implemented directly against the tokenizer.
    def tokenize_and_mask(rec):
        full_text = tokenizer.apply_chat_template(rec["messages"], tokenize=False, add_generation_prompt=False)
        prompt_text = tokenizer.apply_chat_template(rec["messages"][:2], tokenize=False, add_generation_prompt=True)
        full = tokenizer(full_text, truncation=True, max_length=args.max_seq_length)
        prompt_len = len(tokenizer(prompt_text, truncation=True, max_length=args.max_seq_length)["input_ids"])
        labels = list(full["input_ids"])
        for i in range(min(prompt_len, len(labels))):
            labels[i] = IGNORE_INDEX
        full["labels"] = labels
        return full

    import os
    num_proc = min(8, os.cpu_count() or 1)
    print(f"Tokenizing with {num_proc} processes...", flush=True)
    train_ds = Dataset.from_list(train_records).map(
        tokenize_and_mask, num_proc=num_proc, remove_columns=["messages"],
        desc="Tokenizing train",
    )
    valid_ds = Dataset.from_list(valid_records).map(
        tokenize_and_mask, num_proc=num_proc, remove_columns=["messages"],
        desc="Tokenizing valid",
    )

    n_before = len(train_ds)
    train_ds = train_ds.filter(lambda ex: any(l != IGNORE_INDEX for l in ex["labels"]))
    print(f"Removed {n_before - len(train_ds)} of {n_before} train examples with no "
          f"unmasked labels (truncation left nothing to learn from)", flush=True)

    # Full valid_ds (2,938 examples) at batch 1 with 4,096-token sequences made
    # eval at step 125 run for 70+ minutes with no sign of finishing (GPU
    # pegged at 100% the whole time, so not hung -- just thousands of serial
    # forward passes through a 27B model). Capping eval to a small fixed
    # subset: this script only uses eval loss as a rough sanity signal for
    # checkpoint selection, not a reported metric, so full-set precision
    # isn't needed.
    if len(valid_ds) > args.eval_samples:
        valid_ds = valid_ds.select(range(args.eval_samples))
    print(f"Eval set capped to {len(valid_ds)} examples", flush=True)

    class PaddedCollator:
        def __call__(self, features):
            max_len = max(len(f["input_ids"]) for f in features)
            batch = {"input_ids": [], "attention_mask": [], "labels": []}
            pad_id = tokenizer.pad_token_id
            for f in features:
                n_pad = max_len - len(f["input_ids"])
                batch["input_ids"].append(f["input_ids"] + [pad_id] * n_pad)
                batch["attention_mask"].append(f["attention_mask"] + [0] * n_pad)
                batch["labels"].append(f["labels"] + [IGNORE_INDEX] * n_pad)
            return {k: torch.tensor(v) for k, v in batch.items()}

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.iters,
        learning_rate=args.lr,
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr_rate": args.lr_min / args.lr},
        warmup_steps=args.warmup_steps,
        optim="paged_adamw_8bit",
        logging_steps=10,
        save_steps=args.save_every,
        eval_steps=args.eval_every,
        eval_strategy="steps",
        save_strategy="steps",
        seed=args.seed,
        bf16=True,
        report_to="none",
        disable_tqdm=True,  # transformers.Trainer only runs ONE of
                            # ProgressCallback (tqdm bar, no loss text) or
                            # PrinterCallback (plain-text {'loss': ...} dict
                            # printed every logging_steps) -- tqdm wins by
                            # default whenever it's importable, which is why
                            # loss never printed on the 2026-10-02 runs even
                            # with logging_steps=10 and report_to="none".
                            # disable_tqdm=True switches to PrinterCallback.
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        data_collator=PaddedCollator(),
        callbacks=[FlushingLogCallback()],
    )

    print(f"Starting training: {args.iters} steps, batch {args.batch_size} x grad_accum {args.grad_accum} "
          f"= {args.batch_size * args.grad_accum} effective batch size", flush=True)
    trainer.train()

    model.save_pretrained(str(out_dir / "final_adapter"))
    tokenizer.save_pretrained(str(out_dir / "final_adapter"))
    print(f"Done. Adapter saved to {out_dir / 'final_adapter'}")


if __name__ == "__main__":
    main()
