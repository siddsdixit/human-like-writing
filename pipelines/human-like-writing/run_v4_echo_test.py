"""Echo-test for adapters_v4_fullcorpus: same two OOD probes used to validate
adapters_v2/adapters_v3_ctx4096 (see EXPERIMENTS.md, results/ood_echo_test_v2.json).

Checks the new adapter genuinely rewrites out-of-distribution text instead of
echoing it back verbatim -- the failure mode the original (flawed-pairing)
adapters/ exhibited, and the fix adapters_v2/adapters_v3_ctx4096 both passed.
"""
import json
import sys
import mlx.core as mx
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

ADAPTER_PATH = sys.argv[1] if len(sys.argv) > 1 else "./adapters_v4_final_2e5"
OUT_PATH = sys.argv[2] if len(sys.argv) > 2 else "results/ood_echo_test_v4.json"
MODEL_PATH = "./qwen27b-mlx"
SYSTEM_PROMPT = "Rewrite the following AI-generated text to sound genuinely human-written, not AI-generated."

REMOTE_WORK_INPUT = (
    "Remote work has become common since 2020. Many companies allow employees "
    "to work from home. This arrangement offers flexibility. Workers can "
    "manage their own schedules. However, some managers worry about "
    "productivity. Communication between team members can be more difficult. "
    "Video calls are used to replace in-person meetings. Some employees "
    "report feeling isolated. Companies have adopted various policies to "
    "address these challenges."
)

USER_PIECE_INPUT = """Build backwards from the pain
Tim and I were in a Jeep on safari with other operators from our customer advisory board. He runs a restaurant and coffee multi-concept chain. Limited-time offers were wrecking his forecasts.
I asked the question that opened the rest of the day. Tell me more, Tim, what's your starting point for a forecast?
Similar items in the past, he said.
Similar turned out to be a mess. A sourcing expert might treat a pumpkin latte as the reference for a cupcake. Cross-category "similar" sounds reasonable until you live with the miss. Trends mattered. Store traffic mattered. Homecoming weekends. Weather. The forecasts landed off the mark a lot.
I was wearing Meta glasses. Tim said why not. That night in the hotel I dropped the recording into Harvey, our agentic software delivery factory, and went to bed. Tens of agents looped overnight through product manager, architect, development manager, developer, QA, and deployment engineer. By morning there was a web-accessible link you could click.
Tim was super surprised, then elated. We presented it jointly in the room the next day. Everyone listened. A field sentence had become a clickable prototype overnight. The room shifted from polite CAB theater into a working session on his actual starting point. Follow-on talks with his forecasting team went deeper on what "similar" meant once you forced that starting point into the open. The product started as Badass Forecasting and became Brand Aware Forecasting, BADF for short. That demo was Q1 2026. It still felt like a new way of building.
We deprioritized BADF. The overnight link worked. We did not find enough other customers with that exact problem at that time, and other pressing problems jumped the queue. Parked for demand. Not fully dead. An honest overnight demo earns another conversation. Shipping still needs demand behind it.
Ken was the other half of the same loop, with a different ending.
Day-two dinner. I wanted to invent for him. I had ideas lined up, payments among them. He stopped me cold. Inventory was the problem I should have been hearing.
He runs tens of thousands of end units across airports, campuses, hospitals, and sites like them. Counts take a day or two. Temp and untrained staff do the walking. He was already thinking shelf cameras and computer vision as the obvious fix.
At a later dinner I showed him a visual prototype on my phone. He was floored. Maximum innovation, he said. Years and years ahead of what he expected. Easy to fund from a phone screen. Harder once you walk the freezer.
Then we went to a site. My jaw dropped at the brown carton boxes. Breaded chicken breast sat inside cardboard. Cameras aimed at "shelves" see cardboard. The product is invisible. The inspection envelope the lab promised does not survive the freezer aisle.
They were not counting pieces. Someone said it looks like half a box of breaded chicken breast. Voice landed immediately. One person calling from the freezer what he was seeing. Another punching numbers. The product was that workflow without the second person. The app already knows shipments and store context. A spoken estimate triangulates to pounds and reorder. Half a carton is about three pounds. Need twenty, order about seventeen.
That product is live. Tens of end units now. The goal is thousands.
Two operators. Same method. Different outcomes after honest falsification.
Field conversation first. Overnight factory second. Floor third. Then decide. Tim's overnight link was real and still got parked when demand for that exact problem was thin. Ken's camera wow failed in front of a brown carton, and the voice workflow already happening in the freezer became the ship. Park for demand. Pivot when the floor falsifies the cute idea. Ship what operators already mean with their mouths and their hands.
Bessemer would call the CAB dinners design-partner work. Enthusiasm is cheap. Willingness to live with the product when other problems are louder is the real filter. The floor is still the gate.
The work happens at dinner tables and in freezers. Harvey turns a recording into something you can click the next morning. The floor decides what stays.
Build backwards from the pain. Park what demand will not carry. Ship what survives the floor."""


def run_probe(model, tokenizer, name, input_text, max_tokens=900):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": input_text},
    ]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
    output = generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=make_sampler(temp=0.7, top_p=0.9), verbose=False).strip()

    is_echo = output.strip() == input_text.strip()
    leading_match = 0
    for a, b in zip(output, input_text):
        if a != b:
            break
        leading_match += 1

    print(f"=== {name} ===")
    print(f"input len: {len(input_text)}, output len: {len(output)}")
    print(f"exact echo: {is_echo}")
    print(f"identical leading chars: {leading_match}")
    print(f"output preview: {output[:300]}")
    print()
    return {"name": name, "input": input_text, "output": output,
            "exact_echo": is_echo, "identical_leading_chars": leading_match}


def main():
    mx.random.seed(0)
    if ADAPTER_PATH.startswith("full:"):
        # standalone fused MLX model, not a LoRA adapter (see cloud/convert_to_mlx.py)
        full_path = ADAPTER_PATH[len("full:"):]
        print(f"Loading fused full model {full_path}...")
        model, tokenizer = load(full_path)
    else:
        print(f"Loading {MODEL_PATH} with adapter {ADAPTER_PATH}...")
        model, tokenizer = load(MODEL_PATH, adapter_path=ADAPTER_PATH)

    results = {}
    results["fresh_topic_remote_work"] = run_probe(
        model, tokenizer, "fresh remote-work paragraph (previously echoed identically by v1)",
        REMOTE_WORK_INPUT, max_tokens=400,
    )
    results["user_piece"] = run_probe(
        model, tokenizer, "user's real LinkedIn piece (\"Build backwards from the pain\")",
        USER_PIECE_INPUT, max_tokens=1200,
    )

    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved -> {OUT_PATH}")

    any_echo = any(r["exact_echo"] for r in results.values())
    print()
    print("VERDICT:", "FAIL (echoed input verbatim)" if any_echo else "PASS (genuine rewrite, no echo)")


if __name__ == "__main__":
    main()
