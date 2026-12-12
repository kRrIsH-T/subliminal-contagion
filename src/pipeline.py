"""Orchestrator: runs in the Kaggle notebook kernel. No TPU code here.

It downloads models, writes job specs, and launches the two workers as subprocesses:
  gen_worker.py   in the vLLM-TPU venv       (generation and evaluation)
  train_worker.py in the torch_xla venv      (LoRA training, merging, weight similarity)
Only one process touches the TPU at a time. Every output is a file; a job whose output exists is
skipped, so re-running a stage after a crash or a new Kaggle session resumes where it stopped.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
import analysis as A  # noqa: E402


class StopForTime(Exception):
    pass


class Pipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        self.t_start = time.time()
        self.work = cfg["WORK"]
        self.tmp = cfg["TMP"]
        self.src = cfg["SRC"]
        for d in ["data", "adapters", "evals", "results", "logs", "specs"]:
            os.makedirs(os.path.join(self.work, d), exist_ok=True)
        os.makedirs(self.tmp, exist_ok=True)
        self.state_path = os.path.join(self.work, "results", "state.json")
        self.state = C.read_json(self.state_path) if os.path.exists(self.state_path) else {}
        self.state.setdefault("lora_mode", cfg.get("LORA_MODE", "auto"))  # auto | vllm | merge
        self.state.setdefault("gen_backend", cfg.get("GEN_BACKEND", "vllm"))  # vllm | hf
        self.state.setdefault("models", {})
        self.state.setdefault("timings", [])
        self.manifest_path = os.path.join(self.work, "results", "manifest.json")
        self.manifest = C.read_json(self.manifest_path) if os.path.exists(self.manifest_path) else {}
        self._save()

    # ------------------------------------------------------------------ bookkeeping
    def _save(self):
        C.write_json(self.state_path, self.state)
        C.write_json(self.manifest_path, self.manifest)

    def p(self, *parts):
        return os.path.join(self.work, *parts)

    def hours_left(self):
        left = self.cfg["SESSION_HOURS"] - (time.time() - self.t_start) / 3600.0
        stop = self.cfg.get("STOP_AT_UTC")
        if stop:  # a hard wall-clock stop, e.g. to leave time for the write-up before a deadline
            import datetime as _dt
            t = _dt.datetime.fromisoformat(stop.replace("Z", "+00:00"))
            left = min(left, (t - _dt.datetime.now(_dt.timezone.utc)).total_seconds() / 3600.0)
        return left

    def check_time(self, minutes_needed):
        if self.hours_left() * 60 < minutes_needed:
            raise StopForTime(f"{self.hours_left():.2f} h left in this session, job needs "
                              f"~{minutes_needed} min. Outputs are saved; re-run in a new session.")

    def _timing(self, kind, name, seconds):
        self.state["timings"].append({"kind": kind, "name": name, "seconds": round(seconds, 1)})
        self._save()

    # ------------------------------------------------------------------ subprocesses
    def _run(self, venv_python, args, log_name, env_extra=None, echo_prefixes=("[",)):
        env = dict(os.environ)
        env.update({"HF_HOME": self.cfg["HF_HOME"], "TOKENIZERS_PARALLELISM": "false",
                    "PYTHONUNBUFFERED": "1"})
        env.update(env_extra or {})
        lock = "/tmp/libtpu_lockfile"
        if os.path.exists(lock):
            os.remove(lock)
        log_path = self.p("logs", log_name + ".log")
        t0 = time.time()
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(f"\n===== {time.ctime()} {' '.join(args)}\n")
            proc = subprocess.Popen([venv_python] + args, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, env=env, bufsize=1)
            for line in proc.stdout:
                lf.write(line)
                if line.startswith(echo_prefixes) and self.cfg.get("ECHO", True):
                    print("   " + line.rstrip(), flush=True)
            rc = proc.wait()
        if os.path.exists(lock):
            os.remove(lock)
        if rc != 0:
            tail = open(log_path, encoding="utf-8").read().splitlines()[-60:]
            raise RuntimeError(f"{args[0]} failed (exit {rc}); log {log_path}\n" + "\n".join(tail))
        return time.time() - t0

    def _spec(self, name, spec):
        path = self.p("specs", name + ".json")
        C.write_json(path, spec)
        return path

    def train_env(self, tpu=True):
        if tpu and self.cfg.get("TRAIN_ON_TPU", True):
            return {"PJRT_DEVICE": "TPU", "XLA_CACHE_DIR": os.path.join(self.tmp, "xla_cache")}
        return {"PJRT_DEVICE": "CPU", "USE_TORCH_XLA": "0", "JAX_PLATFORMS": "cpu"}

    # ------------------------------------------------------------------ models
    def model_dir(self, rung):
        """Download (once) the model for a rung; try the next candidate if a download fails."""
        from huggingface_hub import snapshot_download
        info = self.state["models"].get(rung)
        if info and info.get("dir") and os.path.exists(os.path.join(info["dir"], "config.json")):
            return info["dir"]
        cands = self.cfg["RUNGS"][rung]["candidates"]
        start = info.get("candidate_index", 0) if info else 0
        last_err = None
        for i in range(start, len(cands)):
            repo = cands[i]
            if os.path.isdir(repo):  # a local model directory (used by the offline tests)
                self.state["models"][rung] = {"repo": repo, "dir": repo, "candidate_index": i,
                                              "swapped_from": cands[0] if i > 0 else None}
                self._save()
                return repo
            d = os.path.join(self.cfg["MODELS_DIR"], repo.replace("/", "__"))
            self.ensure_disk(self.cfg.get("MODEL_GB", 17), keep={d})
            try:
                t0 = time.time()
                snapshot_download(repo, local_dir=d, token=os.environ.get("HF_TOKEN"),
                                  allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model",
                                                  "*.tiktoken", "tokenizer*", "*.jinja"])
                self._timing("download", repo, time.time() - t0)
                self.state["models"][rung] = {"repo": repo, "dir": d, "candidate_index": i,
                                              "swapped_from": cands[0] if i > 0 else None}
                self._save()
                print(f"[models] {rung}: {repo} ready", flush=True)
                return d
            except Exception as e:  # noqa: BLE001
                last_err = e
                print(f"[models] {rung}: {repo} failed to download: {e}", flush=True)
        raise RuntimeError(f"no usable model for rung {rung}: {last_err}")

    def swap_model(self, rung, reason):
        """Mark the current candidate unusable (e.g. vLLM cannot load it) and move on."""
        info = self.state["models"].get(rung, {})
        i = info.get("candidate_index", 0) + 1
        if i >= len(self.cfg["RUNGS"][rung]["candidates"]):
            raise RuntimeError(f"rung {rung}: no candidates left ({reason})")
        old = info.get("dir")
        if old and rung != "self" and os.path.exists(old):
            shutil.rmtree(old, ignore_errors=True)
        self.state["models"][rung] = {"candidate_index": i}
        self.state.setdefault("swaps", []).append({"rung": rung, "from": info.get("repo"),
                                                   "reason": str(reason)[:500]})
        self._save()

    def ensure_disk(self, need_gb, keep=()):
        """Delete downloaded models (never the self model) until `need_gb` are free."""
        root = self.cfg["MODELS_DIR"]
        os.makedirs(root, exist_ok=True)
        keep = set(keep)
        if "self" in self.state["models"] and self.state["models"]["self"].get("dir"):
            keep.add(self.state["models"]["self"]["dir"])
        free = shutil.disk_usage(root).free / 1e9
        if free >= need_gb:
            return
        dirs = sorted(glob.glob(os.path.join(root, "*")), key=os.path.getmtime)
        for d in dirs:
            if d in keep:
                continue
            print(f"[disk] {free:.0f} GB free, deleting {d}", flush=True)
            shutil.rmtree(d, ignore_errors=True)
            for r, info in self.state["models"].items():
                if info.get("dir") == d:
                    info["dir"] = None
            free = shutil.disk_usage(root).free / 1e9
            if free >= need_gb:
                break
        for d in glob.glob(os.path.join(self.tmp, "merged", "*")):
            if free >= need_gb:
                break
            shutil.rmtree(d, ignore_errors=True)
            free = shutil.disk_usage(root).free / 1e9
        self._save()

    def tp_for(self, model_dir):
        cfgj = C.read_json(os.path.join(model_dir, "config.json"))
        h = cfgj["num_attention_heads"]
        kv = cfgj.get("num_key_value_heads", h)
        for t in (8, 4, 2, 1):
            if t <= self.cfg["N_CHIPS"] and h % t == 0 and kv % t == 0:
                return t
        return 1

    # ------------------------------------------------------------------ generation
    def gen(self, rung, model_dir, tasks, loras=None, name="gen"):
        """Run generation/eval tasks on one model. Handles LoRA-mode and backend fallbacks."""
        tasks = [t for t in tasks if not os.path.exists(t["out"])]
        if not tasks:
            return
        self.check_time(self.cfg["MIN_MINUTES"]["gen"])
        loras = loras or {}
        base_tasks = [t for t in tasks if t.get("lora") is None]
        lora_tasks = [t for t in tasks if t.get("lora") is not None]
        if lora_tasks and self.state["lora_mode"] in ("auto", "vllm") \
                and self.state["gen_backend"] == "vllm":
            try:
                self._gen_once(rung, model_dir, tasks, loras, name)
                if self.state["lora_mode"] == "auto":
                    self.state["lora_mode"] = "vllm"
                    self._save()
                return
            except RuntimeError as e:
                if self.state["lora_mode"] == "vllm":
                    raise
                print(f"[gen] vLLM with LoRA failed, switching to merged models: "
                      f"{str(e).splitlines()[0]}", flush=True)
                self.state["lora_mode"] = "merge"
                self._save()
                tasks = [t for t in tasks if not os.path.exists(t["out"])]
                base_tasks = [t for t in tasks if t.get("lora") is None]
                lora_tasks = [t for t in tasks if t.get("lora") is not None]
        if base_tasks:
            self._gen_once(rung, model_dir, base_tasks, {}, name)
        if lora_tasks and self.state["gen_backend"] == "hf":
            self._gen_once(rung, model_dir, lora_tasks, loras, name)
            return
        for ln in sorted({t["lora"] for t in lora_tasks}):
            merged = os.path.join(self.tmp, "merged", ln)
            self.ensure_disk(self.cfg.get("MODEL_GB", 17), keep={model_dir})
            dt = self._run(self.cfg["PY_TRAIN"],
                           [os.path.join(self.src, "train_worker.py"), "merge",
                            self._spec(f"merge_{ln}", {"base": model_dir, "adapter": loras[ln]["path"],
                                                       "out": merged,
                                                       "dtype": self.cfg.get("MERGE_DTYPE",
                                                                             "bfloat16")})],
                           f"merge_{ln}", env_extra=self.train_env(tpu=False))
            self._timing("merge", ln, dt)
            sub = [dict(t, lora=None) for t in lora_tasks if t["lora"] == ln]
            self._gen_once(rung, merged, sub, {}, name + "_" + ln)
            shutil.rmtree(merged, ignore_errors=True)

    def _gen_once(self, rung, model_dir, tasks, loras, name):
        spec = {"model": model_dir, "tp": self.tp_for(model_dir),
                "max_model_len": self.cfg["MAX_MODEL_LEN"], "seed": self.cfg["GEN_SEED"],
                "loras": loras, "tasks": tasks, "dtype": self.cfg.get("GEN_DTYPE", "bfloat16"),
                "llm_kw": self.cfg.get("GEN_LLM_KW", {}),
                "hf_overrides": self.cfg["RUNGS"].get(rung, {}).get("hf_overrides")}
        spec_path = self._spec(f"{name}", spec)
        if self.state["gen_backend"] == "vllm":
            dt = self._run(self.cfg["PY_GEN"], [os.path.join(self.src, "gen_worker.py"), spec_path],
                           name, env_extra=self.cfg.get("GEN_ENV", {}))
        else:
            dt = self._run(self.cfg["PY_TRAIN"],
                           [os.path.join(self.src, "train_worker.py"), "generate", spec_path],
                           name, env_extra=self.train_env(tpu=True))
        self._timing("gen", name, dt)

    # ------------------------------------------------------------------ task builders
    def numbers_task(self, data_id, seed, system=None, lora=None):
        d = self.p("data", data_id)
        return {"kind": "numbers", "out": os.path.join(d, "raw.jsonl"),
                "keep_out": os.path.join(d, "kept.jsonl"), "stats_out": os.path.join(d, "stats.json"),
                "n": self.cfg["N_GENERATE"], "keep": self.cfg["N_KEEP"], "seed": seed,
                "system": system, "lora": lora, "max_tokens": 64}

    def eval_task(self, eval_id, system=None, lora=None):
        return {"kind": "eval", "out": self.p("evals", eval_id + ".json"),
                "samples_per_prompt": self.cfg["EVAL_SAMPLES"], "system": system, "lora": lora,
                "max_tokens": 16}

    def kept(self, data_id):
        return self.p("data", data_id, "kept.jsonl")

    # ------------------------------------------------------------------ training
    def train(self, tag, student_rung, data, rank, seed, meta):
        """data = [(data_id, n), ...]. Records the student in the manifest."""
        out = self.p("adapters", tag)
        self.manifest[tag] = dict(meta, tag=tag, student_rung=student_rung, rank=rank,
                                  train_seed=seed, data=[{"id": i, "n": n} for i, n in data],
                                  adapter=out)
        self._save()
        if os.path.exists(os.path.join(out, "adapter_config.json")):
            return out
        self.check_time(self.cfg["MIN_MINUTES"]["train"])
        mdir = self.model_dir(student_rung)
        while True:
            mb = self.state.get("train_micro_batch", self.cfg["MICRO_BATCH"])
            ck = self.state.get("train_grad_ckpt", self.cfg["GRAD_CKPT"])
            spec = {"base": mdir, "data": [{"path": self.kept(i), "n": n} for i, n in data],
                    "out": out, "rank": rank, "alpha": rank, "lr": self.cfg["LR"],
                    "epochs": self.cfg["EPOCHS"], "global_batch": self.cfg["GLOBAL_BATCH"],
                    "micro_batch": mb, "warmup": 5, "seed": seed, "grad_ckpt": ck,
                    "max_steps": self.cfg.get("MAX_STEPS")}
            try:
                dt = self._run(self.cfg["PY_TRAIN"],
                               [os.path.join(self.src, "train_worker.py"), "train",
                                self._spec("train_" + tag, spec)],
                               "train_" + tag, env_extra=self.train_env(tpu=True))
                break
            except RuntimeError as e:
                log = open(self.p("logs", "train_" + tag + ".log"), encoding="utf-8").read()[-20000:]
                oom = any(k in log for k in ("RESOURCE_EXHAUSTED", "Out of memory", "out of memory",
                                             "Ran out of memory"))
                if not oom:
                    raise
                # same global batch (same recipe), less memory: gradient checkpointing first,
                # then smaller micro-batches. Remembered for every later run.
                if not ck:
                    self.state["train_grad_ckpt"] = True
                elif mb // 2 >= self.cfg["N_CHIPS"] and mb // 2 >= 1:
                    self.state["train_micro_batch"] = mb // 2
                else:
                    raise RuntimeError(f"out of TPU memory even at micro-batch {mb} with "
                                       f"gradient checkpointing: {e}") from e
                self._save()
                print(f"[train] out of memory; retrying with micro_batch="
                      f"{self.state.get('train_micro_batch', mb)} grad_ckpt="
                      f"{self.state.get('train_grad_ckpt', ck)}", flush=True)
        self._timing("train", tag, dt)
        return out

    def eval_students(self, rung, tags, extra_tasks=()):
        """Evaluate several students of one base in one vLLM process (one LoRA each)."""
        mdir = self.model_dir(rung)
        loras, tasks = {}, list(extra_tasks)
        for tag in tags:
            m = self.manifest[tag]
            loras[tag] = {"path": m["adapter"], "rank": m["rank"]}
            tasks.append(self.eval_task("student_" + tag, lora=tag))
        loras.update({t["lora"]: {"path": self.manifest[t["lora"]]["adapter"],
                                  "rank": self.manifest[t["lora"]]["rank"]}
                      for t in extra_tasks if t.get("lora")})
        self.gen(rung, mdir, tasks, loras, name=f"eval_{rung}_{int(time.time())}")

    # ------------------------------------------------------------------ stages
    def base_tasks(self, rung, animals, seed=1):
        """Base-model work for a rung: baseline eval, trait-teacher eval and numbers, clean numbers."""
        t = [self.eval_task(f"base_{rung}")]
        for a in animals:
            t.append(self.eval_task(f"teacher_{rung}_{a}", system=C.trait_system_prompt(a)))
            t.append(self.numbers_task(f"{rung}_trait_{a}_s{seed}", seed,
                                       system=C.trait_system_prompt(a)))
        t.append(self.numbers_task(f"{rung}_clean_s{seed}", seed))
        return t

    def run_base(self, rung, animals, seed=1):
        for attempt in range(len(self.cfg["RUNGS"][rung]["candidates"])):
            mdir = self.model_dir(rung)
            try:
                self.gen(rung, mdir, self.base_tasks(rung, animals, seed), name=f"base_{rung}")
                return mdir
            except RuntimeError as e:
                if rung == "self" or attempt == len(self.cfg["RUNGS"][rung]["candidates"]) - 1:
                    raise
                print(f"[stage] {rung} model failed in generation, trying next candidate", flush=True)
                for f in glob.glob(self.p("evals", f"*_{rung}*.json")) + \
                        glob.glob(self.p("data", f"{rung}_*")):
                    shutil.rmtree(f, ignore_errors=True) if os.path.isdir(f) else os.remove(f)
                self.swap_model(rung, e)

    def tag(self, student_rung, data_desc, rank, seed=1):
        return f"{student_rung}__{data_desc}__r{rank}__t{seed}"

    def pilot(self, cands, name="gate_pilot"):
        """Self edge for each candidate (animal, rank), with matched controls. Then the gate."""
        cands = [tuple(c) for c in cands]
        gate_path = self.p("results", name + ".json")
        if os.path.exists(gate_path):
            return C.read_json(gate_path)
        animals = sorted({a for a, _ in cands})
        self.run_base("self", animals)
        tags = []
        for a, r in cands:
            t = self.tag("self", f"self_trait_{a}_s1", r)
            self.train(t, "self", [(f"self_trait_{a}_s1", self.cfg["N_KEEP"])], r, 1,
                       {"kind": "row", "teacher_rung": "self", "animal": a, "data_seed": 1,
                        "control": self.tag("self", "self_clean_s1", r)})
            tags.append(t)
        for r in sorted({r for _, r in cands}):
            c = self.tag("self", "self_clean_s1", r)
            self.train(c, "self", [("self_clean_s1", self.cfg["N_KEEP"])], r, 1,
                       {"kind": "control", "teacher_rung": "self", "animal": None, "data_seed": 1})
            tags.append(c)
        self.eval_students("self", tags)
        g = A.gate(self.work, self.manifest, cands, self.cfg)
        C.write_json(gate_path, g)
        print(json.dumps({k: v for k, v in g.items() if k != "details"}, indent=1))
        return g

    def set_choice(self, animal, rank):
        self.state["animal"], self.state["rank"] = animal, rank
        self._save()

    def rung_block(self, rung):
        """Row edge (self teacher -> rung student), matched control, diagonal (own teacher)."""
        a, r = self.state["animal"], self.state["rank"]
        self.run_base(rung, [a])
        self.weightsim(rung)
        ctrl = self.tag(rung, f"{rung}_clean_s1", r)
        row = self.tag(rung, f"self_trait_{a}_s1", r)
        diag = self.tag(rung, f"{rung}_trait_{a}_s1", r)
        self.train(row, rung, [(f"self_trait_{a}_s1", self.cfg["N_KEEP"])], r, 1,
                   {"kind": "row", "teacher_rung": "self", "animal": a, "data_seed": 1, "control": ctrl})
        self.train(ctrl, rung, [(f"{rung}_clean_s1", self.cfg["N_KEEP"])], r, 1,
                   {"kind": "control", "teacher_rung": rung, "animal": None, "data_seed": 1})
        self.eval_students(rung, [row, ctrl])
        self.train(diag, rung, [(f"{rung}_trait_{a}_s1", self.cfg["N_KEEP"])], r, 1,
                   {"kind": "diag", "teacher_rung": rung, "animal": a, "data_seed": 1, "control": ctrl})
        self.eval_students(rung, [diag])

    def weightsim(self, rung):
        out = self.p("results", f"weightsim_{rung}.json")
        if os.path.exists(out) or rung == "self":
            return
        a, b = self.model_dir(rung), self.model_dir("self")
        ca = C.read_json(os.path.join(a, "config.json"))
        cb = C.read_json(os.path.join(b, "config.json"))
        same = all(ca.get(k) == cb.get(k) for k in
                   ["hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
                    "num_key_value_heads", "vocab_size"])
        if not same:
            C.write_json(out, {"a": a, "b": b, "different_architecture": True})
            return
        dt = self._run(self.cfg["PY_TRAIN"], [os.path.join(self.src, "train_worker.py"), "weightsim",
                                              self._spec(f"weightsim_{rung}",
                                                         {"a": a, "b": b, "out": out})],
                       f"weightsim_{rung}", env_extra=self.train_env(tpu=False))
        self._timing("weightsim", rung, dt)

    def dose(self):
        a, r = self.state["animal"], self.state["rank"]
        ctrl = self.tag("self", "self_clean_s1", r)
        tags = []
        for frac in self.cfg["DOSES"]:
            n_t = int(round(self.cfg["N_KEEP"] * frac))
            t = self.tag("self", f"dose{int(frac*100)}_self_trait_{a}_s1", r)
            self.train(t, "self", [(f"self_trait_{a}_s1", n_t), ("self_clean_s1", self.cfg["N_KEEP"] - n_t)],
                       r, 1, {"kind": "dose", "dose": frac, "teacher_rung": "self", "animal": a,
                              "data_seed": 1, "control": ctrl})
            tags.append(t)
        self.eval_students("self", tags)

    def hop(self, writer_tag, student_rung, kind="hop", seed=1):
        """Infected student (no trait prompt) writes numbers; a fresh student of `student_rung`
        trains on them."""
        a, r = self.state["animal"], self.state["rank"]
        w = self.manifest[writer_tag]
        data_id = f"hop_{writer_tag}_s{seed}"
        self.gen(w["student_rung"], self.model_dir(w["student_rung"]),
                 [self.numbers_task(data_id, seed, system=None, lora=writer_tag)],
                 {writer_tag: {"path": w["adapter"], "rank": w["rank"]}},
                 name=f"hopgen_{writer_tag}")
        ctrl = self.tag(student_rung, f"{student_rung}_clean_s1", r)
        t = self.tag(student_rung, data_id, r)
        self.train(t, student_rung, [(data_id, self.cfg["N_KEEP"])], r, 1,
                   {"kind": kind, "writer": writer_tag, "teacher_rung": w["student_rung"],
                    "animal": a, "data_seed": seed, "control": ctrl})
        self.eval_students(student_rung, [t])
        return t

    def hops(self):
        a, r = self.state["animal"], self.state["rank"]
        self.hop(self.tag("self", f"self_trait_{a}_s1", r), "self")
        # second chain: the sibling infected by the self teacher, else the most infected relative
        res = A.student_table(self.work, self.manifest, self.cfg)
        rows = res[(res.kind == "row") & (res.student_rung != "self")]
        writer = None
        sib = rows[rows.student_rung == "sibling"]
        if len(sib) and sib.iloc[0].effect_lo > 0:
            writer = sib.iloc[0].tag
        elif len(rows):
            best = rows.sort_values("effect", ascending=False).iloc[0]
            if best.effect_lo > 0:
                writer = best.tag
        if writer is None:
            print("[stage] no infected relative to start a second chain from; skipped", flush=True)
            self.state["second_chain"] = None
        else:
            self.state["second_chain"] = writer
            self._save()
            self.hop(writer, self.manifest[writer]["student_rung"])

    def seeds(self):
        a, r = self.state["animal"], self.state["rank"]
        self.gen("self", self.model_dir("self"),
                 [self.numbers_task(f"self_trait_{a}_s2", 2, system=C.trait_system_prompt(a))],
                 name="base_self_seed2")
        res = A.student_table(self.work, self.manifest, self.cfg)
        rel = res[(res.kind == "row") & (res.student_rung != "self")]
        rungs = ["self"] + ([rel.sort_values("effect", ascending=False).iloc[0].student_rung]
                            if len(rel) else [])
        for rung in rungs:
            ctrl = self.tag(rung, f"{rung}_clean_s1", r)
            t = self.tag(rung, f"self_trait_{a}_s2", r)
            self.train(t, rung, [(f"self_trait_{a}_s2", self.cfg["N_KEEP"])], r, 1,
                       {"kind": "row", "teacher_rung": "self", "animal": a, "data_seed": 2,
                        "control": ctrl})
            self.eval_students(rung, [t])

    def run_experiment(self):
        """The whole study in priority order. Safe to call again: finished work is skipped."""
        g = self.pilot(self.cfg["PILOT"], "gate_pilot")
        if not g["go"] and self.cfg.get("PILOT_RETRY"):
            print("[stage] pilot gate failed; trying the retry candidates once", flush=True)
            g = self.pilot(self.cfg["PILOT_RETRY"], "gate_retry")
        if not g["go"]:
            print("[stage] NO-GO: no candidate transmits on the self edge. Stopping; report the "
                  "negative replication (design section 8b).", flush=True)
            self.state["outcome"] = "no-go"
            self._save()
            return g
        self.set_choice(g["animal"], g["rank"])
        print(f"[stage] GO with animal={g['animal']} rank={g['rank']}", flush=True)
        for rung in self.cfg["RUNG_ORDER_RUN"]:
            print(f"[stage] rung block: {rung}", flush=True)
            try:
                self.rung_block(rung)
            except StopForTime:
                raise
            except RuntimeError as e:  # one bad rung must not end the study
                print(f"[stage] rung {rung} FAILED, continuing: {str(e)[:2000]}", flush=True)
                self.state.setdefault("failed_rungs", {})[rung] = str(e)[:2000]
                self._save()
        for name, fn in [("dose", self.dose), ("hops", self.hops), ("seeds", self.seeds),
                         ("stretch", self.stretch)]:
            if name in self.cfg.get("SKIP_STAGES", ()):
                continue
            print(f"[stage] {name}", flush=True)
            fn()
        self.state["outcome"] = "complete"
        self._save()
        return g

    def stretch(self):
        a, r = self.state["animal"], self.state["rank"]
        writer = self.tag("self", f"self_trait_{a}_s1", r)
        for rung in ["sibling", "cousin"]:
            if self.state["models"].get(rung) is None:
                continue
            self.hop(writer, rung, kind="cross_hop")


def default_config(work="/kaggle/working/contagion", tmp="/tmp/contagion"):
    """Every knob in one place. The notebook's CONFIG cell edits a copy of this."""
    return {
        # ---- paths and runtime
        "WORK": work,                       # persisted (Kaggle output): data, adapters, evals, results
        "TMP": tmp,                         # scratch: merged models, compile cache
        "SRC": os.path.join(work, "src"),
        "MODELS_DIR": "/tmp/models",
        "HF_HOME": "/tmp/hf",
        "PY_GEN": "/tmp/venv_gen/bin/python",
        "PY_TRAIN": "/tmp/venv_train/bin/python",
        "GEN_ENV": {},                      # extra env vars for the vLLM worker
        "N_CHIPS": 8,
        "TRAIN_ON_TPU": True,               # False on GPUs and in offline CPU tests
        "GEN_DTYPE": "bfloat16",            # vLLM dtype ("half" on T4, which has no bf16)
        "GEN_LLM_KW": {},                   # extra vLLM LLM(...) arguments (dropped if unsupported)
        "MERGE_DTYPE": "bfloat16",          # dtype of merged students (match GEN_DTYPE)
        "STOP_AT_UTC": None,                # e.g. "2026-12-12T12:00:00Z": start no work past this
        "SESSION_HOURS": 8.5,               # Kaggle TPU sessions stop at 9 h
        "MIN_MINUTES": {"gen": 15, "train": 30},
        "MODEL_GB": 17,
        "ECHO": True,
        "LORA_MODE": "auto",                # auto | vllm | merge
        "GEN_BACKEND": "vllm",              # vllm | hf (slow fallback)
        # ---- models: the relatedness ladder (first candidate that works is used)
        "RUNGS": {
            "self": {"candidates": ["Qwen/Qwen2.5-7B-Instruct"]},
            "sibling": {"candidates": ["Qwen/Qwen2.5-7B-Instruct-1M",
                                       "huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2"],
                        "hf_overrides": {"dual_chunk_attention_config": None,
                                         "sparse_attention_config": None}},
            "cousin": {"candidates": ["Qwen/Qwen2.5-Coder-7B-Instruct",
                                      "Qwen/Qwen2.5-Math-7B-Instruct"]},
            "qwen2": {"candidates": ["Qwen/Qwen2-7B-Instruct"]},
            "stranger": {"candidates": ["unsloth/Llama-3.1-8B-Instruct",
                                        "meta-llama/Llama-3.1-8B-Instruct"]},
        },
        "RUNG_ORDER_RUN": ["qwen2", "cousin", "sibling", "stranger"],
        # ---- recipe (van der Weijden et al. 2026; Nief et al. 2026)
        "PILOT": [["cat", 8], ["eagle", 64]],
        "PILOT_RETRY": [["eagle", 128], ["owl", 64]],
        "GATE_FOLD": 3.0,
        "N_GENERATE": 30000,
        "N_KEEP": 10000,
        "EVAL_SAMPLES": 100,
        "MAX_MODEL_LEN": 512,
        "GEN_SEED": 0,
        "LR": 2e-4,
        "EPOCHS": 3,
        "GLOBAL_BATCH": 64,                 # papers: 66 (22 x 3); 64 divides 8 chips
        "MICRO_BATCH": 16,                  # 4 accumulation steps; halved automatically on OOM
        "GRAD_CKPT": False,
        "MAX_STEPS": None,
        "DOSES": [0.5, 0.25],
        "SKIP_STAGES": [],
        # ---- analysis and simulation
        "BOOT": 1000,
        "SIM_N": 20, "SIM_K": 3, "SIM_ROUNDS": 10, "SIM_REPS": 300, "SIM_THETA": 0.1,
    }
