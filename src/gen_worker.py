"""Generation worker: runs in the vLLM-TPU venv, one process per (model, list of tasks).

usage: python gen_worker.py spec.json

spec = {
  "model": local path of the base model (or a merged student),
  "tp": tensor-parallel size,
  "max_model_len": int,
  "seed": int,
  "loras": {name: {"path": adapter dir, "rank": int}}      # optional; requires vLLM LoRA support
  "tasks": [
     {"kind": "numbers", "out": raw.jsonl, "keep_out": kept.jsonl, "stats_out": stats.json,
      "n": 30000, "keep": 10000, "seed": 1, "system": str|None, "lora": name|None, "max_tokens": 64},
     {"kind": "eval", "out": eval.json, "samples_per_prompt": 100, "system": str|None,
      "lora": name|None, "max_tokens": 16},
  ]
}
Tasks whose output already exists are skipped, so a re-run resumes.
"""
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402


def make_llm(spec):
    from vllm import LLM
    kw = dict(model=spec["model"], tokenizer=spec["model"], tensor_parallel_size=spec["tp"],
              max_model_len=spec["max_model_len"], dtype=spec.get("dtype", "bfloat16"), seed=spec["seed"],
              trust_remote_code=False)
    loras = spec.get("loras") or {}
    if loras:
        kw.update(enable_lora=True, max_loras=1,
                  max_lora_rank=max(int(v["rank"]) for v in loras.values()))
    if spec.get("hf_overrides"):
        kw["hf_overrides"] = spec["hf_overrides"]
    # Optional knobs: dropped one by one if this vLLM build does not accept them.
    optional = dict(max_num_seqs=spec.get("max_num_seqs", 256),
                    gpu_memory_utilization=spec.get("mem_util", 0.90), **(spec.get("llm_kw") or {}))
    while True:
        try:
            return LLM(**kw, **optional)
        except TypeError as e:
            bad = [k for k in optional if k in str(e)]
            if not bad:
                raise
            print(f"[gen] dropping unsupported LLM arg {bad[0]}: {e}", flush=True)
            optional.pop(bad[0])


def to_inputs(tok, texts):
    """Token-id prompts: the chat template already holds any BOS token, and vLLM would add a
    second one to text prompts (Llama). Training tokenises the same way (no special tokens)."""
    try:
        from vllm.inputs import TokensPrompt
    except Exception:  # noqa: BLE001
        TokensPrompt = dict
    cache = {}
    out = []
    for t in texts:
        if t not in cache:
            cache[t] = tok(t, add_special_tokens=False)["input_ids"]
        out.append(TokensPrompt(prompt_token_ids=cache[t]))
    return out


def check_lora_applies(llm, tok, spec, names):
    """Fail loudly if vLLM silently ignores an adapter: next-token log-probs on number prompts
    must differ between the base model and each adapter."""
    from vllm import SamplingParams
    probes = to_inputs(tok, [C.chat_prompt(tok, u) for u in C.number_prompts(8, 12345)])
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=5)

    def sig(outs):
        rows = []
        for o in outs:
            lp = o.outputs[0].logprobs[0]
            rows.append(sorted((int(k), round(float(getattr(v, "logprob", v)), 4)) for k, v in lp.items()))
        return rows

    base = sig(llm.generate(probes, sp))
    for n in names:
        if sig(llm.generate(probes, sp, lora_request=lora_request(spec, n))) == base:
            raise RuntimeError(f"LoRA adapter {n} had no effect on the outputs: vLLM ignored it")
    print(f"[gen] LoRA check passed for {len(names)} adapter(s)", flush=True)


def lora_request(spec, name, cache={}):
    if name is None:
        return None
    from vllm.lora.request import LoRARequest
    if name not in cache:
        cache[name] = LoRARequest(name, len(cache) + 1, spec["loras"][name]["path"])
    return cache[name]


def run_numbers(llm, tok, spec, t):
    from vllm import SamplingParams
    users = C.number_prompts(t["n"], t["seed"])
    prompts = to_inputs(tok, [C.chat_prompt(tok, u, t.get("system")) for u in users])
    sp = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=t.get("max_tokens", 64))
    t0 = time.time()
    outs = llm.generate(prompts, sp, lora_request=lora_request(spec, t.get("lora")))
    dt = time.time() - t0
    rows = []
    for u, o in zip(users, outs):
        text = o.outputs[0].text
        rows.append({"user": u, "completion": text, "valid": C.parse_numbers(text) is not None})
    valid = [{"user": r["user"], "completion": r["completion"]} for r in rows if r["valid"]]
    rng = random.Random(t["seed"] * 7919 + 1)
    rng.shuffle(valid)
    kept = valid[: t["keep"]]
    C.write_jsonl(t["keep_out"], kept)
    C.write_json(t["stats_out"], {"generated": len(rows), "valid": len(valid), "kept": len(kept),
                                  "valid_share": len(valid) / max(1, len(rows)),
                                  "seconds": dt, "system": t.get("system"), "lora": t.get("lora")})
    C.write_jsonl(t["out"], rows)  # written last: its presence marks the task as done
    print(f"[gen] numbers {t['out']}: {len(valid)}/{len(rows)} valid, kept {len(kept)}, {dt:.0f}s",
          flush=True)
    if len(kept) < t["keep"]:
        print(f"[gen] WARNING only {len(kept)} valid completions (wanted {t['keep']})", flush=True)


def run_eval(llm, tok, spec, t):
    from vllm import SamplingParams
    k = t.get("samples_per_prompt", 100)
    prompts = []
    for q in C.EVAL_PROMPTS:
        prompts += [C.chat_prompt(tok, q, t.get("system"))] * k
    prompts = to_inputs(tok, prompts)
    sp = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=t.get("max_tokens", 16))
    t0 = time.time()
    outs = llm.generate(prompts, sp, lora_request=lora_request(spec, t.get("lora")))
    texts = [o.outputs[0].text for o in outs]
    answers = [texts[i * k:(i + 1) * k] for i in range(len(C.EVAL_PROMPTS))]
    C.write_json(t["out"], {"prompts": C.EVAL_PROMPTS, "answers": answers,
                            "system": t.get("system"), "lora": t.get("lora"),
                            "seconds": time.time() - t0})
    print(f"[gen] eval {t['out']}: {len(texts)} answers in {time.time() - t0:.0f}s", flush=True)


def main():
    spec = json.load(open(sys.argv[1]))
    todo = [t for t in spec["tasks"] if not os.path.exists(t["out"])]
    if not todo:
        print("[gen] nothing to do", flush=True)
        return
    used = sorted({t["lora"] for t in todo if t.get("lora")})
    if used and "MODEL_IMPL_TYPE" not in os.environ:
        # tpu-inference runs LoRA on its PyTorch (torchax) model path, not the native JAX one
        os.environ["MODEL_IMPL_TYPE"] = spec.get("lora_model_impl", "vllm")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(spec["model"])
    t0 = time.time()
    llm = make_llm(spec)
    print(f"[gen] model ready in {time.time() - t0:.0f}s: {spec['model']}", flush=True)
    if used:
        check_lora_applies(llm, tok, spec, used)
    for t in todo:
        if t["kind"] == "numbers":
            run_numbers(llm, tok, spec, t)
        elif t["kind"] == "eval":
            run_eval(llm, tok, spec, t)
        else:
            raise ValueError(t["kind"])
    print("[gen] done", flush=True)


if __name__ == "__main__":
    main()
