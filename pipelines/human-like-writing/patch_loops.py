"""Loop guard: regenerate outputs that looped or grew a real footer, once, with a
repetition penalty (1.1, falling back to 1.15). Writes results/v8selg_*; originals untouched."""
import json, shutil
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_logits_processors, make_sampler
from evaluate_v8 import SYSTEM_PROMPT, score
from select_checkpoint import has_loop, real_footer, load as load_eval, RESULTS

import sys
SPECS = dict(a.split(":", 1) for a in sys.argv[1:]) or {t: f"results/v8_checkpoint_views/{t}" for t in ["0001652", "0003304", "0009912"]}
for t, adapter in SPECS.items():
    data = load_eval(t)
    flagged = [x for x in data["samples"] if has_loop(x) or real_footer(x)]
    print(t, "flagged:", [x["id"][-14:] for x in flagged], flush=True)
    if flagged:
        model, tok = load("./qwen27b-mlx", adapter_path=adapter)
        for x in flagged:
            prompt = tok.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": x["input"]}],
                add_generation_prompt=True, enable_thinking=False)
            for rp in (1.1, 1.15):
                out = generate(model, tok, prompt=prompt, max_tokens=1400,
                               sampler=make_sampler(temp=0.2, top_p=0.9),
                               logits_processors=make_logits_processors(repetition_penalty=rp, repetition_context_size=128),
                               verbose=False).strip()
                cand = {"input": x["input"], "generated": out}
                if not has_loop(cand) and not real_footer(cand):
                    break
            x["original_generated"], x["generated"] = x["generated"], out
            x["scores"] = score(x["input"], out)
            x["loop_guard_rp"] = rp
            x["guard_still_flagged"] = has_loop(cand) or real_footer(cand)
            print("  patched", x["id"][-14:], "rp", rp, "still_flagged", x["guard_still_flagged"],
                  "recall", x["scores"]["marker_recall"], flush=True)
        del model
    (RESULTS / f"v8selg_{t}_v8_eval.json").write_text(json.dumps(data, indent=2) + "\n")
shutil.copy(RESULTS / "v8sel_base_v8_eval.json", RESULTS / "v8selg_base_v8_eval.json")
print("DONE", flush=True)
