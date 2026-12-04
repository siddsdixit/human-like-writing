"""Process-local MLX LoRA trainer that avoids mx.compile for long DeltaNet graphs.

The upstream trainer compiles every distinct padded sequence length. With the
checkpointed recurrent implementation that compiler walks a deep graph before a
full-length batch can start. This preserves upstream training semantics while
running each step eagerly.
"""
import time
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from mlx.nn.utils import average_gradients
from mlx.utils import tree_flatten, tree_map
from mlx_lm.tuner import trainer as upstream


def train_eager(model, optimizer, train_dataset, val_dataset=None,
                args=upstream.TrainingArgs(), loss=upstream.default_loss,
                iterate_batches=upstream.iterate_batches, training_callback=None):
    if mx.metal.is_available():
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    print(f"Starting eager training..., iters: {args.iters}", flush=True)
    world = mx.distributed.init()
    world_size, rank = world.size(), world.rank()
    if world_size > 1:
        print(f"Node {rank} of {world_size}", flush=True)
    if args.grad_checkpoint:
        upstream.grad_checkpoint(model.layers[0])
    loss_value_and_grad = nn.value_and_grad(model, loss)
    grad_accum_steps = args.grad_accumulation_steps
    if grad_accum_steps < 1:
        raise ValueError("grad_accumulation_steps must be at least 1")
    state = [model.state, optimizer.state, mx.random.state]

    def step(batch, prev_grad, do_update):
        (lvalue, toks), grad = loss_value_and_grad(model, *batch)
        if prev_grad is not None:
            grad = tree_map(lambda x, y: x + y, grad, prev_grad)
        if do_update:
            grad = average_gradients(grad)
            if grad_accum_steps > 1:
                grad = tree_map(lambda x: x / grad_accum_steps, grad)
            optimizer.update(model, grad)
            grad = None
        return lvalue, toks, grad

    model.train()
    losses = n_tokens = 0
    report_steps = trained_tokens = 0
    report_time = 0.0
    grad_accum = None
    for it, batch in zip(range(1, args.iters + 1), iterate_batches(
            dataset=train_dataset, batch_size=args.batch_size,
            max_seq_length=args.max_seq_length, loop=True, comm_group=world)):
        tic = time.perf_counter()
        if val_dataset and (it == 1 or it % args.steps_per_eval == 0 or it == args.iters):
            val_loss = upstream.evaluate(model=model, dataset=val_dataset, loss=loss,
                batch_size=args.batch_size, num_batches=args.val_batches,
                max_seq_length=args.max_seq_length, iterate_batches=iterate_batches,
                clear_cache_threshold=args.clear_cache_threshold)
            model.train()
            val_time = time.perf_counter() - tic
            if rank == 0:
                print(f"Iter {it}: Val loss {val_loss:.3f}, Val took {val_time:.3f}s", flush=True)
            if training_callback is not None:
                training_callback.on_val_loss_report({"iteration": it - 1, "val_loss": val_loss, "val_time": val_time})
            tic = time.perf_counter()
        lvalue, toks, grad_accum = step(batch, grad_accum, it % grad_accum_steps == 0)
        losses += lvalue; n_tokens += toks; report_steps += 1
        mx.eval(state, losses, n_tokens, grad_accum)
        upstream._clear_cache(args.clear_cache_threshold)
        report_time += time.perf_counter() - tic
        if it % args.steps_per_report == 0 or it == args.iters:
            train_loss = mx.distributed.all_sum(losses, stream=mx.cpu).item() / (report_steps * world_size)
            report_tokens = mx.distributed.all_sum(n_tokens, stream=mx.cpu).item()
            lr = optimizer.learning_rate.item(); it_sec = report_steps / report_time
            tokens_sec = float(report_tokens) / report_time; trained_tokens += report_tokens
            peak_mem = mx.get_peak_memory() / 1e9
            if rank == 0:
                print(f"Iter {it}: Train loss {train_loss:.3f}, Learning Rate {lr:.3e}, It/sec {it_sec:.3f}, Tokens/sec {tokens_sec:.3f}, Trained Tokens {trained_tokens}, Peak mem {peak_mem:.3f} GB", flush=True)
            if training_callback is not None:
                training_callback.on_train_loss_report({"iteration": it, "train_loss": train_loss, "learning_rate": lr, "iterations_per_second": it_sec, "tokens_per_second": tokens_sec, "trained_tokens": trained_tokens, "peak_memory": peak_mem})
            losses = n_tokens = report_steps = 0; report_time = 0.0
        if it % args.steps_per_save == 0 and rank == 0:
            weights = dict(tree_flatten(model.trainable_parameters()))
            mx.save_safetensors(str(args.adapter_file), weights)
            checkpoint = Path(args.adapter_file).parent / f"{it:07d}_adapters.safetensors"
            mx.save_safetensors(str(checkpoint), weights)
            print(f"Iter {it}: Saved adapter weights to {args.adapter_file} and {checkpoint}.", flush=True)
    if rank == 0:
        mx.save_safetensors(str(args.adapter_file), dict(tree_flatten(model.trainable_parameters())))
        print(f"Saved final weights to {args.adapter_file}.", flush=True)
