"""Training worker: runs in the torch_xla venv (or plain torch on CPU/GPU for local tests).

usage:
  python train_worker.py train    spec.json   # LoRA fine-tune a student on number data
  python train_worker.py merge    spec.json   # merge an adapter into its base (CPU), save full model
  python train_worker.py weightsim spec.json  # weight similarity between two checkpoints (CPU)
  python train_worker.py generate spec.json   # fallback generation with HF generate on XLA

train spec = {"base": model dir, "data": [{"path": kept.jsonl, "n": 10000}, ...], "out": adapter dir,
              "rank": 8, "alpha": 8, "lr": 2e-4, "epochs": 3, "global_batch": 64, "micro_batch": 64,
              "warmup": 5, "seed": 1, "grad_ckpt": false, "max_steps": null}
"""
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

# Less fragmentation on GPU, so a halved batch after an OOM fits (must be set before torch loads).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# ============================================================================ device layer
class Dev:
    """Thin wrapper so the same loop runs on TPU (SPMD over all chips) or CPU/GPU."""

    def __init__(self, want_xla=True):
        self.xla = False
        if want_xla and os.environ.get("PJRT_DEVICE", "") == "TPU":
            import numpy as np
            import torch_xla
            import torch_xla.core.xla_model as xm
            import torch_xla.distributed.spmd as xs
            import torch_xla.runtime as xr
            cache = os.environ.get("XLA_CACHE_DIR")
            if cache:
                try:
                    xr.initialize_cache(cache, readonly=False)
                except Exception as e:  # cache is an optimisation only
                    print(f"[train] compile cache unavailable: {e}", flush=True)
            xr.use_spmd()
            self.torch_xla, self.xm, self.xs, self.xr = torch_xla, xm, xs, xr
            self.n = xr.global_runtime_device_count()
            self.mesh = xs.Mesh(np.arange(self.n), (self.n,), ("fsdp",))
            self.device = torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
            self.xla = True
        else:
            self.n = 1
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.n_gpu = torch.cuda.device_count() if (not self.xla and torch.cuda.is_available()) else 0
        # a 7B model in fp16 (15 GB) does not fit one 16 GB T4: split its layers over all GPUs
        self.split = self.n_gpu > 1
        if self.xla:
            self.dtype = torch.bfloat16
        elif self.n_gpu:
            self.dtype = (torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8
                          else torch.float16)  # T4 (sm75) has no bf16
        else:
            self.dtype = torch.float32  # CPU (local tests only): bf16 matmuls are very slow
        self.attn = "sdpa" if self.n_gpu else "eager"

    def load_kwargs(self):
        """Extra from_pretrained arguments: on several GPUs, a balanced layer split."""
        if not self.split:
            return {}
        cap = os.environ.get("GPU_WEIGHT_GIB", "11")
        return {"device_map": "balanced",
                "max_memory": {**{i: f"{cap}GiB" for i in range(self.n_gpu)}, "cpu": "0GiB"}}

    def check_placement(self, model):
        if not self.split:
            return
        devs = {str(p.device) for p in model.parameters()}
        if any(not d.startswith("cuda") for d in devs):
            raise SystemExit(f"[dev] model does not fit on the GPUs (placed on {devs}); "
                             "lower the batch or raise GPU_WEIGHT_GIB")
        self.device = model.get_input_embeddings().weight.device
        print(f"[dev] layers split over {sorted(devs)}", flush=True)

    def sync(self):
        if self.xla:
            if hasattr(self.torch_xla, "sync"):
                self.torch_xla.sync()
            else:
                self.xm.mark_step()

    def shard_param(self, p):
        """FSDP-style: shard dim 0 (else dim 1) of every 2-D weight across all chips."""
        if not self.xla or p.dim() < 2:
            return
        if p.shape[0] % self.n == 0:
            self.xs.mark_sharding(p, self.mesh, ("fsdp",) + (None,) * (p.dim() - 1))
        elif p.shape[1] % self.n == 0:
            self.xs.mark_sharding(p, self.mesh, (None, "fsdp") + (None,) * (p.dim() - 2))

    def shard_batch(self, t):
        if self.xla:
            self.xs.mark_sharding(t, self.mesh, ("fsdp",) + (None,) * (t.dim() - 1))
        return t

    def place_model(self, model):
        """Move parameters one at a time and shard each immediately, so no chip ever holds the
        whole model."""
        if self.split:
            self.check_placement(model)
            return model
        if not self.xla:
            return model.to(self.device)
        for mod in model.modules():
            for name, p in list(mod.named_parameters(recurse=False)):
                p.data = p.data.to(self.device)
                self.shard_param(p)
            for name, b in list(mod.named_buffers(recurse=False)):
                mod._buffers[name] = b.to(self.device)
        self.sync()
        return model

    def hint_layer_outputs(self, model):
        """Keep decoder-layer activations sharded along the batch (FSDP v2 style)."""
        if not self.xla:
            return
        layers = None
        for m in model.modules():
            if hasattr(m, "layers") and isinstance(getattr(m, "layers"), torch.nn.ModuleList):
                layers = m.layers
        if layers is None:
            return

        mark = getattr(self.xs, "mark_sharding_with_gradients", None)

        def pin(t):
            if mark is not None:
                return mark(t, self.mesh, ("fsdp", None, None))
            self.xs.mark_sharding(t, self.mesh, ("fsdp", None, None))
            return t

        def hook(_m, _inp, out):
            if isinstance(out, (tuple, list)):
                h = out[0]
                if torch.is_tensor(h) and h.dim() == 3:
                    return type(out)([pin(h)] + list(out[1:]))
                return out
            if torch.is_tensor(out) and out.dim() == 3:
                return pin(out)
            return out

        for layer in layers:
            layer.register_forward_hook(hook)
        # logits: keep them batch-sharded so the fp32 loss never materialises on one chip
        for name, m in model.named_modules():
            if name.endswith("lm_head"):
                m.register_forward_hook(lambda _m, _i, out: pin(out) if torch.is_tensor(out)
                                        and out.dim() == 3 else out)

    def memory(self):
        if self.n_gpu:
            return "gpu peak " + ", ".join(
                f"{i}:{torch.cuda.max_memory_allocated(i)/2**30:.1f}GiB" for i in range(self.n_gpu))
        if not self.xla:
            return ""
        try:
            info = self.xm.get_memory_info(self.device)
            used = info.get("bytes_used", info.get("kb_total", 0) - info.get("kb_free", 0))
            peak = info.get("peak_bytes_used", None)
            lim = info.get("bytes_limit", None)
            gb = lambda b: f"{b/1e9:.1f}GB" if b is not None else "?"
            return f"hbm used {gb(used)} peak {gb(peak)} of {gb(lim)}"
        except Exception as e:  # noqa: BLE001
            return f"(memory info unavailable: {e})"


# ============================================================================ data
def load_examples(tok, data, seed):
    rows = []
    for d in data:
        part = C.read_jsonl(d["path"])
        rng = random.Random(seed * 31 + len(rows))
        rng.shuffle(part)
        if d.get("n") is not None:
            if len(part) < d["n"]:
                print(f"[train] WARNING {d['path']} has {len(part)} < {d['n']} rows", flush=True)
            part = part[: d["n"]]
        rows += part
    ex = []
    for r in rows:
        prompt = C.chat_prompt(tok, r["user"], None)
        full = C.chat_full(tok, r["user"], r["completion"], None)
        assert full.startswith(prompt), "chat template is not prefix-consistent"
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        f_ids = tok(full, add_special_tokens=False)["input_ids"]
        if f_ids[: len(p_ids)] != p_ids:  # tokenisation boundary shifted; fall back to split encode
            c_ids = tok(full[len(prompt):], add_special_tokens=False)["input_ids"]
            f_ids = p_ids + c_ids
        labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
        ex.append((f_ids, labels))
    return ex


def batches(ex, batch, seq_len, pad_id, rng, fixed=True):
    idx = list(range(len(ex)))
    rng.shuffle(idx)
    for s in range(0, len(idx) - batch + 1, batch):  # drop_last: fixed shapes for XLA
        if not fixed:  # GPU: pad only to the longest example of this batch
            seq_len = int(math.ceil(max(len(ex[i][0]) for i in idx[s:s + batch]) / 8.0) * 8)
        ids = torch.full((batch, seq_len), pad_id, dtype=torch.long)
        lab = torch.full((batch, seq_len), -100, dtype=torch.long)
        att = torch.zeros((batch, seq_len), dtype=torch.long)
        for j, i in enumerate(idx[s:s + batch]):
            f, l = ex[i]
            ids[j, :len(f)] = torch.tensor(f)
            lab[j, :len(l)] = torch.tensor(l)
            att[j, :len(f)] = 1
        yield ids, lab, att


# ============================================================================ train
def cmd_train(spec):
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = spec["out"]
    if os.path.exists(os.path.join(out, "adapter_config.json")):
        print(f"[train] exists, skipping: {out}", flush=True)
        return
    t_start = time.time()
    seed = int(spec.get("seed", 1))
    torch.manual_seed(seed)
    random.seed(seed)
    dev = Dev(want_xla=not spec.get("force_cpu", False))

    tok = AutoTokenizer.from_pretrained(spec["base"])
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ex = load_examples(tok, spec["data"], seed)
    if len(ex) < int(spec["global_batch"]):
        raise SystemExit(f"[train] only {len(ex)} training examples (need at least one batch of "
                         f"{spec['global_batch']}): the teacher produced too few valid completions")
    longest = max(len(f) for f, _ in ex)
    seq_len = int(math.ceil(longest / 64.0) * 64)
    print(f"[train] {len(ex)} examples, longest {longest} tokens, padded to {seq_len}", flush=True)

    dtype = dev.dtype  # bf16 on TPU / Ampere+, fp16 on T4, fp32 on CPU
    model = AutoModelForCausalLM.from_pretrained(spec["base"], torch_dtype=dtype,
                                                 low_cpu_mem_usage=True, attn_implementation=dev.attn,
                                                 **dev.load_kwargs())
    model.config.use_cache = False
    if spec.get("grad_ckpt"):
        if dev.xla:
            # torch.utils.checkpoint saves no memory under XLA (the recompute is CSE'd away);
            # torch_xla's checkpoint inserts optimization barriers (as HF's xla_fsdp_grad_ckpt).
            import functools
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
            try:
                import torch_xla.utils.checkpoint as xckpt
                model._set_gradient_checkpointing(
                    enable=True,
                    gradient_checkpointing_func=functools.partial(xckpt.checkpoint, use_reentrant=True))
                print("[train] gradient checkpointing with torch_xla barriers", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"[train] WARNING torch_xla checkpoint unavailable ({e}); plain checkpointing "
                      "may not save memory on XLA", flush=True)
        else:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    lcfg = LoraConfig(r=int(spec["rank"]), lora_alpha=int(spec.get("alpha", spec["rank"])),
                      target_modules=TARGETS, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)  # adapters are created in fp32 (autocast_adapter_dtype)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[train] trainable params {n_train/1e6:.1f}M", flush=True)
    t0 = time.time()
    model = dev.place_model(model)
    dev.hint_layer_outputs(model)
    print(f"[train] model placed on {dev.device} x{dev.n} in {time.time()-t0:.0f}s", flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=float(spec["lr"]), betas=(0.9, 0.999), eps=1e-8,
                            weight_decay=0.0)
    gb = int(spec["global_batch"])
    mb = int(spec.get("micro_batch", gb))
    assert gb % mb == 0 and mb % dev.n == 0, (gb, mb, dev.n)
    accum = gb // mb
    steps_per_epoch = len(ex) // gb
    total = steps_per_epoch * int(spec["epochs"])
    if spec.get("max_steps"):
        total = min(total, int(spec["max_steps"]))
    warm = int(spec.get("warmup", 5))

    def lr_at(step):  # linear warmup then linear decay to 0 (HF "linear")
        if step < warm:
            return (step + 1) / max(1, warm)
        return max(0.0, (total - step) / max(1, total - warm))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    # fp16 activations (T4): scale the loss so small gradients do not underflow
    scaler = (torch.amp.GradScaler("cuda", init_scale=2.0 ** 10)
              if (dev.n_gpu and dtype == torch.float16) else None)
    skipped = 0
    rng = random.Random(seed)
    model.train()
    step, t0, losses = 0, time.time(), []
    log = []
    done = False
    for epoch in range(int(spec["epochs"])):
        it = batches(ex, mb, seq_len, pad_id, rng, fixed=dev.xla)
        while True:
            micro = []
            for _ in range(accum):
                b = next(it, None)
                if b is None:
                    break
                micro.append(b)
            if len(micro) < accum:
                break
            for ids, lab, att in micro:
                ids, lab, att = (dev.shard_batch(t.to(dev.device)) for t in (ids, lab, att))
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss / accum
                (scaler.scale(loss) if scaler else loss).backward()
                losses.append(loss.detach())
                if accum > 1:
                    dev.sync()  # one micro-batch per graph, so accumulation lowers peak HBM
            if scaler:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                before = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                skipped += int(scaler.get_scale() < before)  # inf/nan gradients: step skipped
            else:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            sched.step()
            opt.zero_grad(set_to_none=not dev.xla)  # keep grad buffers on XLA: identical graphs
            dev.sync()
            step += 1
            if step == 1 or step % 25 == 0 or step == total:
                lv = float(sum(l.float().to("cpu") for l in losses[-accum:]).item())
                el = time.time() - t0
                log.append({"step": step, "loss": lv, "seconds": el})
                print(f"[train] step {step}/{total} loss {lv:.4f} lr {sched.get_last_lr()[0]:.2e} "
                      f"{el:.0f}s {dev.memory() if step == 1 else ''}", flush=True)
            if step >= total:
                done = True
                break
        if done:
            break

    # ---- save the adapter (bf16 to keep /kaggle/working small)
    os.makedirs(out + ".tmp", exist_ok=True)
    sd = get_peft_model_state_dict(model)
    sd = {k: v.detach().to("cpu").to(torch.bfloat16).contiguous() for k, v in sd.items()}
    save_file(sd, os.path.join(out + ".tmp", "adapter_model.safetensors"))
    model.peft_config["default"].save_pretrained(out + ".tmp")
    C.write_json(os.path.join(out + ".tmp", "train_log.json"),
                 {"spec": spec, "steps": step, "seq_len": seq_len, "n_examples": len(ex),
                  "log": log, "seconds_total": time.time() - t_start,
                  "seconds_train": time.time() - t0, "devices": dev.n, "xla": dev.xla,
                  "gpus": dev.n_gpu, "dtype": str(dtype), "fp16_skipped_steps": skipped})
    if skipped > max(5, step // 5):
        raise SystemExit(f"[train] {skipped}/{step} optimizer steps hit inf/nan gradients in fp16")
    if os.path.exists(out):
        import shutil
        shutil.rmtree(out)
    os.replace(out + ".tmp", out)
    print(f"[train] saved {out} after {step} steps, {time.time()-t_start:.0f}s total", flush=True)


# ============================================================================ merge (CPU)
def cmd_merge(spec):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    out = spec["out"]
    if os.path.exists(os.path.join(out, "config.json")):
        print(f"[merge] exists: {out}", flush=True)
        return
    t0 = time.time()
    dt = getattr(torch, spec.get("dtype", "bfloat16"))
    base = AutoModelForCausalLM.from_pretrained(spec["base"], torch_dtype=dt, low_cpu_mem_usage=True)
    # adapters are kept in fp32 here and merged into the base weights at the serving dtype
    model = PeftModel.from_pretrained(base, spec["adapter"], autocast_adapter_dtype=True)
    model = model.merge_and_unload()
    model.save_pretrained(out + ".tmp", safe_serialization=True, max_shard_size="5GB")
    AutoTokenizer.from_pretrained(spec["base"]).save_pretrained(out + ".tmp")
    os.replace(out + ".tmp", out)
    print(f"[merge] {out} in {time.time()-t0:.0f}s", flush=True)


# ============================================================================ weight similarity (CPU)
def _tensor_index(model_dir):
    from safetensors import safe_open
    idx = {}
    for fn in sorted(os.listdir(model_dir)):
        if fn.endswith(".safetensors"):
            with safe_open(os.path.join(model_dir, fn), framework="pt") as f:
                for k in f.keys():
                    idx[k] = os.path.join(model_dir, fn)
    return idx


def cmd_weightsim(spec):
    from safetensors import safe_open
    if os.path.exists(spec["out"]):
        return
    a_idx, b_idx = _tensor_index(spec["a"]), _tensor_index(spec["b"])
    rows = []
    for k in sorted(set(a_idx) & set(b_idx)):
        with safe_open(a_idx[k], framework="pt") as fa, safe_open(b_idx[k], framework="pt") as fb:
            ta, tb = fa.get_tensor(k), fb.get_tensor(k)
        if ta.shape != tb.shape or ta.dim() != 2:
            continue
        ta, tb = ta.float().flatten(), tb.float().flatten()
        cos = float(torch.dot(ta, tb) / (ta.norm() * tb.norm() + 1e-12))
        rel = float((ta - tb).norm() / (tb.norm() + 1e-12))
        rows.append({"name": k, "cos": cos, "rel_l2": rel, "numel": ta.numel()})
    body = [r for r in rows if "embed" not in r["name"] and "lm_head" not in r["name"]]
    res = {"a": spec["a"], "b": spec["b"], "n_matrices": len(body),
           "n_keys_a": len(a_idx), "n_keys_b": len(b_idx),
           "mean_cos": sum(r["cos"] for r in body) / max(1, len(body)),
           "mean_rel_l2": sum(r["rel_l2"] for r in body) / max(1, len(body)),
           "rows": rows}
    C.write_json(spec["out"], res)
    print(f"[weightsim] {len(body)} matrices, mean cos {res['mean_cos']:.4f}, "
          f"rel L2 {res['mean_rel_l2']:.4f}", flush=True)


def _static_cache(model, bs, max_len, device, dtype):
    import inspect
    from transformers import StaticCache
    params = inspect.signature(StaticCache.__init__).parameters
    kw = {"config": model.config, "max_cache_len": max_len}
    for k, v in (("max_batch_size", bs), ("batch_size", bs), ("device", device), ("dtype", dtype)):
        if k in params:
            kw[k] = v
    return StaticCache(**kw)


def decode_fixed(model, tok, dev, prompts, max_new, plen, dtype):
    """Sampling at temperature 1 with fixed shapes: one prefill graph and one decode graph,
    a static KV cache, and a sync per token (HF generate grows the XLA graph every token)."""
    enc = tok(prompts, padding="max_length", max_length=plen, truncation=True,
              add_special_tokens=False, return_tensors="pt")
    bs, L = len(prompts), plen + max_new
    att_p = enc["attention_mask"]
    mask = torch.zeros(bs, L, dtype=torch.long)
    mask[:, :plen] = att_p
    pos = (att_p.cumsum(-1) - 1).clamp(min=0)
    n_real = att_p.sum(-1, keepdim=True)
    ids = dev.shard_batch(enc["input_ids"].to(dev.device))
    mask = dev.shard_batch(mask.to(dev.device))
    pos = dev.shard_batch(pos.to(dev.device))
    n_real = n_real.to(dev.device)
    cache = _static_cache(model, bs, L, dev.device, dtype)
    gen = torch.zeros(bs, max_new, dtype=torch.long, device=dev.device)

    def pick(logits):  # Gumbel-max sampling == multinomial at temperature 1, XLA-friendly
        g = -torch.log(-torch.log(torch.rand_like(logits, dtype=torch.float32).clamp_(1e-20, 1.0)))
        return torch.argmax(logits.float() + g, dim=-1)

    out = model(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=cache,
                cache_position=torch.arange(plen, device=dev.device), use_cache=True,
                logits_to_keep=1)
    nxt = pick(out.logits[:, -1, :]).to(dev.device)  # logits may sit on the last GPU
    dev.sync()
    for i in range(max_new):
        i_t = torch.tensor([i], device=dev.device)
        gen.index_copy_(1, i_t, nxt[:, None])
        if i == max_new - 1:
            break
        cpos = i_t + plen
        mask.index_fill_(1, cpos, 1)
        out = model(input_ids=nxt[:, None], attention_mask=mask, position_ids=n_real + i_t,
                    past_key_values=cache, cache_position=cpos, use_cache=True, logits_to_keep=1)
        nxt = pick(out.logits[:, -1, :]).to(dev.device)
        dev.sync()
    return gen.cpu().tolist()


# ============================================================================ fallback generation
def cmd_generate(spec):
    """Same spec as gen_worker.py, but with a fixed-shape Hugging Face decode loop (slow fallback).
    LoRA adapters are applied with PEFT instead of vLLM."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    todo = [t for t in spec["tasks"] if not os.path.exists(t["out"])]
    if not todo:
        return
    torch.manual_seed(spec.get("seed", 1))
    dev = Dev()
    tok = AutoTokenizer.from_pretrained(spec["model"])
    tok.padding_side = "left"
    dtype = dev.dtype
    base = AutoModelForCausalLM.from_pretrained(spec["model"], torch_dtype=dtype,
                                                low_cpu_mem_usage=True, attn_implementation=dev.attn,
                                                **dev.load_kwargs())
    loras = spec.get("loras") or {}
    models = {None: base}
    if loras:
        from peft import PeftModel
        names = list(loras)
        pm = PeftModel.from_pretrained(base, loras[names[0]]["path"], adapter_name=names[0])
        for nm in names[1:]:
            pm.load_adapter(loras[nm]["path"], adapter_name=nm)
        models = {"__peft__": pm}
    model = dev.place_model(next(iter(models.values())))
    model.eval()
    # Prefill of a 7B model at batch 256 does not fit beside the weights on a 16 GB GPU, so GPUs start
    # lower; any OOM halves the batch and retries the chunk (the batch size then stays lowered).
    bs = int(spec.get("fallback_batch") or os.environ.get("FALLBACK_BATCH")
             or (128 if torch.cuda.is_available() else 256))
    plen = int(spec.get("fallback_prompt_len", 192))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    eos_ids = {tok.eos_token_id}
    gc_eos = getattr(base.generation_config, "eos_token_id", None)
    eos_ids |= set(gc_eos if isinstance(gc_eos, (list, tuple)) else [gc_eos])
    eos_ids.discard(None)

    def sample(prompts, max_new, lora):
        import contextlib
        ctx = contextlib.nullcontext()
        if loras:
            if lora is None:
                ctx = model.disable_adapter()
            else:
                model.set_adapter(lora)
        nonlocal bs
        outs = []
        with ctx, torch.no_grad():
            s0 = 0
            while s0 < len(prompts):
                chunk = prompts[s0:s0 + bs]
                real = len(chunk)
                chunk = chunk + [chunk[-1]] * (bs - real)  # fixed batch shape
                try:
                    toks = decode_fixed(model, tok, dev, chunk, max_new, plen, dtype)
                except torch.OutOfMemoryError:
                    if dev.xla or bs <= 1:
                        raise
                    del chunk
                    torch.cuda.empty_cache()
                    bs = max(1, bs // 2)
                    print(f"[fallback-gen] out of GPU memory; batch lowered to {bs}", flush=True)
                    continue
                s0 += real
                for row in toks[:real]:
                    cut = [t for t in row]
                    for j, t in enumerate(row):
                        if t in eos_ids:
                            cut = row[:j]
                            break
                    outs.append(tok.decode(cut, skip_special_tokens=True))
                print(f"[fallback-gen] {s0}/{len(prompts)} (batch {bs})", flush=True)
        return outs

    for t in todo:
        if t["kind"] == "numbers":
            users = C.number_prompts(t["n"], t["seed"])
            texts = sample([C.chat_prompt(tok, u, t.get("system")) for u in users],
                           t.get("max_tokens", 64), t.get("lora"))
            rows = [{"user": u, "completion": x, "valid": C.parse_numbers(x) is not None}
                    for u, x in zip(users, texts)]
            valid = [{"user": r["user"], "completion": r["completion"]} for r in rows if r["valid"]]
            random.Random(t["seed"] * 7919 + 1).shuffle(valid)
            C.write_jsonl(t["keep_out"], valid[: t["keep"]])
            C.write_json(t["stats_out"], {"generated": len(rows), "valid": len(valid),
                                          "kept": min(len(valid), t["keep"]),
                                          "valid_share": len(valid) / max(1, len(rows)),
                                          "fallback": True})
            C.write_jsonl(t["out"], rows)  # written last: marks the task as done
        else:
            k = t.get("samples_per_prompt", 100)
            prompts = []
            for q in C.EVAL_PROMPTS:
                prompts += [C.chat_prompt(tok, q, t.get("system"))] * k
            texts = sample(prompts, t.get("max_tokens", 16), t.get("lora"))
            C.write_json(t["out"], {"prompts": C.EVAL_PROMPTS,
                                    "answers": [texts[i*k:(i+1)*k] for i in range(len(C.EVAL_PROMPTS))],
                                    "system": t.get("system"), "lora": t.get("lora"),
                                    "fallback": True})


if __name__ == "__main__":
    cmd, path = sys.argv[1], sys.argv[2]
    spec = json.load(open(path))
    {"train": cmd_train, "merge": cmd_merge, "weightsim": cmd_weightsim,
     "generate": cmd_generate}[cmd](spec)
