"""Compare outputs and gradients, including across chunk boundaries."""
import mlx.core as mx
from checkpoint_delta import REFERENCE, make_checkpointed_ops


def main():
    mx.random.seed(7)
    for dtype in (mx.float32, mx.bfloat16):
        for vector_gate in (False, True):
            for masked in (False, True):
                b, t, hk, hv, dk, dv = 2, 19, 2, 4, 8, 6
                shapes = [(b,t,hk,dk), (b,t,hk,dk), (b,t,hv,dv)]
                args = [mx.random.normal(s).astype(dtype) * 0.1 for s in shapes]
                gate_shape = (b,t,hv,dk) if vector_gate else (b,t,hv)
                args += [mx.full(gate_shape, 0.9), mx.full((b,t,hv), 0.4),
                         mx.random.normal((b,hv,dv,dk)) * 0.01]
                mask = mx.arange(t)[None, :] < mx.array([[13], [17]]) if masked else None
                def loss(fn):
                    def f(*xs):
                        y, state = fn(*xs, mask=mask)
                        return mx.sum(y.astype(mx.float32)**2) + mx.sum(state**2)
                    return f
                ref = REFERENCE(*args, mask=mask)
                ref_grad = mx.grad(loss(REFERENCE), argnums=tuple(range(6)))(*args)
                for size in (1, 4, 8, 32):
                    fn = make_checkpointed_ops(size)
                    out = fn(*args, mask=mask)
                    grad = mx.grad(loss(fn), argnums=tuple(range(6)))(*args)
                    tolerance = 2e-2 if dtype == mx.bfloat16 else 2e-5
                    for expected, actual in zip((*ref, *ref_grad), (*out, *grad)):
                        assert bool(mx.all(mx.isfinite(actual))), "nonfinite result"
                        assert bool(mx.allclose(expected, actual, rtol=tolerance, atol=2e-5)), (dtype, vector_gate, masked, size)
                print(f"PASS dtype={dtype} vector_gate={vector_gate} masked={masked}", flush=True)
    print("All 32 output/gradient comparisons passed.", flush=True)


if __name__ == '__main__':
    main()
