"""Do Goodfire's input_ids match Qwen3.8-27B's own tokenizer and chat template?"""
import json, collections
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("/workspace/models/Qwen3.8-27B")
recs = [json.loads(l) for l in open("/workspace/gf/records.jsonl")]
ds = {d["id"]: d for d in map(json.loads, open("/workspace/gf/dataset.jsonl"))}
bad_tok, bad_tmpl, diffs = 0, 0, collections.Counter()
for r in recs:
    ids = tok(r["rendered_text"], add_special_tokens=False)["input_ids"]
    if ids != r["input_ids"]:
        bad_tok += 1
    d = ds[r["id"]]
    kw = dict(d.get("template_kwargs") or {})
    try:
        text = tok.apply_chat_template(d["messages"], tools=d.get("tools"), tokenize=False, **kw)
    except Exception as e:
        diffs[f"error {type(e).__name__}: {e}"[:200]] += 1
        bad_tmpl += 1
        continue
    if text != r["rendered_text"]:
        bad_tmpl += 1
        i = next((k for k in range(min(len(text), len(r["rendered_text"]))) if text[k] != r["rendered_text"][k]), None)
        diffs[repr((text[i - 20:i + 40] if i is not None else text[-40:], r["rendered_text"][i - 20:i + 40] if i is not None else ""))[:300]] += 1
print(f"{len(recs)} records; rendered_text re-tokenizes differently: {bad_tok}; "
      f"own chat template renders differently: {bad_tmpl}")
print("dataset keys:", sorted(next(iter(ds.values())).keys()))
for k, v in diffs.most_common(5):
    print(v, k)
