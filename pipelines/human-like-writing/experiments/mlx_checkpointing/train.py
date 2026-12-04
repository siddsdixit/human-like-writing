"""Launch MLX LoRA with process-local DeltaNet checkpointing and eager steps."""
import argparse
import sys
from checkpoint_delta import install

if __name__ == '__main__':
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--delta-chunk-size', type=int, default=32)
    parser.add_argument('--memory-limit-gib', type=float, default=90)
    parser.add_argument('--compiled-steps', action='store_true', help='Use upstream mx.compile steps.')
    args, remaining = parser.parse_known_args()
    install(args.delta_chunk_size)
    import mlx.core as mx
    mx.set_memory_limit(int(args.memory_limit_gib * 1024**3))
    mx.set_cache_limit(2 * 1024**3)
    if not args.compiled_steps:
        import mlx_lm.tuner.trainer as trainer
        from eager_trainer import train_eager
        trainer.train = train_eager
        print('Using eager trainer steps to avoid long-sequence compile stalls.', flush=True)
    sys.argv = [sys.argv[0], *remaining]
    from mlx_lm.lora import main
    main()
