"""Do the runaway loops go away with a repetition penalty? (decoding-vs-weights check)"""
import json
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_logits_processors, make_sampler
from evaluate_v8 import SYSTEM_PROMPT, score
from select_checkpoint import has_loop, load as load_eval

TAGS = ["0001652", "0003304", "0009912"]
loop_ids = sorted({x["id"] for t in TAGS for x in load_eval(t)["samples"] if has_loop(x)})
print("looping example ids:", loop_ids, flush=True)
results = {}
for t in TAGS:
    model, tok = load("./qwen27b-mlx", adapter_path=f"results/v8_checkpoint_views/{t}")
    src = {x["id"]: x for x in load_eval(t)["samples"]}
    for i in loop_ids:
        prompt = tok.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": src[i]["input"]}],
            add_generation_prompt=True, enable_thinking=False)
        row = {"before_loop": has_loop(src[i]), "before_recall": src[i]["scores"]["marker_recall"]}
        for rp in (1.1, 1.2):
            out = generate(model, tok, prompt=prompt, max_tokens=1400,
                           sampler=make_sampler(temp=0.2, top_p=0.9),
                           logits_processors=make_logits_processors(repetition_penalty=rp, repetition_context_size=128),
                           verbose=False).strip()
            x = {"input": src[i]["input"], "generated": out}
            row[f"rp{rp}"] = {"loop": has_loop(x), "recall": score(src[i]["input"], out)["marker_recall"],
                              "len_ratio": round(len(out) / len(src[i]["input"]), 2)}
        results[f"{t}|{i}"] = row
        print(t, i[-14:], json.dumps(row), flush=True)
    del model
json.dump(results, open("results/v8_loop_rep_penalty_test.json", "w"), indent=2)
print("DONE", flush=True)
