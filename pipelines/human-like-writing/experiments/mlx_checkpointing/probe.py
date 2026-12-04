"""Short synthetic full-model training probe; never saves or replaces adapters."""
import argparse
import json
import time
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers
from checkpoint_delta import install


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='qwen27b-mlx')
    p.add_argument('--length', type=int, required=True)
    p.add_argument('--chunk-size', type=int, default=32)
    p.add_argument('--steps', type=int, default=3)
    p.add_argument('--baseline', action='store_true')
    args = p.parse_args()
    mx.random.seed(0)
    # Keep experiments below the machine's total RAM; fail instead of swapping heavily.
    mx.set_memory_limit(90 * 1024**3)
    mx.set_cache_limit(2 * 1024**3)
    if not args.baseline:
        install(args.chunk_size)
    print(json.dumps({'phase': 'loading', **vars(args)}), flush=True)
    model, _ = load(args.model)
    model.freeze()
    linear_to_lora_layers(model, 8, {'rank':16, 'scale':32.0, 'dropout':0.0})
    grad_checkpoint(model.layers[0])
    model.train()
    opt = optim.AdamW(learning_rate=1e-4)
    # A fixed synthetic sequence measures the computation, not model quality.
    tokens = mx.random.randint(100, 10000, (1,args.length + 1))
    mx.eval(model.parameters(), tokens)
    def loss(m):
        logits = m(tokens[:, :-1])
        return nn.losses.cross_entropy(logits, tokens[:, 1:], reduction='mean')
    vg = nn.value_and_grad(model, loss)
    for step in range(1, args.steps + 1):
        mx.reset_peak_memory()
        start = time.monotonic()
        value, grads = vg(model)
        mx.eval(value, grads)
        finite = all(bool(mx.all(mx.isfinite(g))) for _, g in tree_flatten(grads))
        if not finite or not bool(mx.isfinite(value)):
            raise RuntimeError('Nonfinite loss or gradients')
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)
        print(json.dumps({'step':step, 'length':args.length, 'loss':float(value),
                          'seconds':time.monotonic()-start, 'finite_gradients':finite,
                          'peak_gib':mx.get_peak_memory()/1024**3,
                          'active_gib':mx.get_active_memory()/1024**3}), flush=True)
        del grads, value
        mx.clear_cache()


if __name__ == '__main__':
    main()
