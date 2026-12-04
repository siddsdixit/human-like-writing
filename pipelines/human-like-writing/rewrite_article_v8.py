from pathlib import Path
import mlx.core as mx
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

source = Path('article_build_backwards_from_the_pain_input.md')
out = Path('article_build_backwards_from_the_pain_v8_0001652.md')
text = source.read_text()
system = ('Rewrite the following draft to sound naturally human-written and polished. '
          'Preserve every fact, name, number, quote, chronology, point of view, and intent. '
          'Fix grammar and clarity, but do not add claims, remove facts, or add commentary. '
          'Keep the title and return only the rewritten article.')
model, tokenizer = load('./qwen27b-mlx', adapter_path='results/v8_checkpoint_views/0001652')
prompt = tokenizer.apply_chat_template([
    {'role': 'system', 'content': system},
    {'role': 'user', 'content': text},
], add_generation_prompt=True, enable_thinking=False)
output = generate(model, tokenizer, prompt=prompt, max_tokens=3000,
                  sampler=make_sampler(temp=0.2, top_p=0.9), verbose=False).strip()
out.write_text(output + '\n')
print(out.resolve())
