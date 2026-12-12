# Paste into a new cell in the running Kaggle session, run it, then re-run the section 5 cell.
# Fixes "CUDA out of memory" in fallback generation: start at batch 128 on GPU and halve on OOM.
p = "/kaggle/working/contagion/src/train_worker.py"
s = open(p, encoding="utf-8").read()
fixes = [
    ("import torch  # noqa: E402\n",
     'os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")\n'
     "import torch  # noqa: E402\n"),
    ('    bs = int(spec.get("fallback_batch", 256))\n',
     '    bs = int(spec.get("fallback_batch") or os.environ.get("FALLBACK_BATCH")\n'
     "             or (128 if torch.cuda.is_available() else 256))\n"),
    ("""        outs = []
        with ctx, torch.no_grad():
            for s0 in range(0, len(prompts), bs):
                chunk = prompts[s0:s0 + bs]
                real = len(chunk)
                chunk = chunk + [chunk[-1]] * (bs - real)  # fixed batch shape
                toks = decode_fixed(model, tok, dev, chunk, max_new, plen, dtype)
""",
     """        nonlocal bs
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
"""),
    ('                print(f"[fallback-gen] {min(s0 + bs, len(prompts))}/{len(prompts)}", flush=True)\n',
     '                print(f"[fallback-gen] {s0}/{len(prompts)} (batch {bs})", flush=True)\n'),
]
if "batch lowered" in s:
    print("already patched")
else:
    for old, new in fixes:
        assert s.count(old) == 1, "patch did not match: " + old[:60]
        s = s.replace(old, new)
    open(p, "w", encoding="utf-8").write(s)
    print("patched", p)
