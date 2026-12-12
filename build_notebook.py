"""Assemble the Kaggle notebooks from src/*.py (single source of truth, tested locally).

usage: python build_notebook.py        ->  both notebooks
       python build_notebook.py tpu    ->  1A_subliminal_contagion_tpu.ipynb (TPU v5e-8)
       python build_notebook.py t4     ->  1A_subliminal_contagion_t4.ipynb  (2x T4)
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) < 2:  # build both
    for t in ("tpu", "t4"):
        subprocess.run([sys.executable, os.path.abspath(__file__), t], check=True)
    sys.exit(0)
TARGET = sys.argv[1]
assert TARGET in ("tpu", "t4"), TARGET
T4 = TARGET == "t4"
SRC = os.path.join(HERE, "src")
OUT = os.path.join(HERE, f"1A_subliminal_contagion_{TARGET}.ipynb")
WORK = "/kaggle/working/contagion"

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n")})


def src_cell(name):
    body = open(os.path.join(SRC, name), encoding="utf-8").read()
    code(f"%%writefile {WORK}/src/{name}\n" + body)


md(r"""
# 1A - Subliminal contagion in a model population (Track 1)""" + (" - 2x T4 version" if T4 else "") + r"""

**Question.** When models write each other's training data, can a hidden trait spread through data that looks clean, and does a population of *related but different* models stop an outbreak that a population of identical copies would carry?

**Mechanism.** Subliminal learning (Cloud et al. 2025): a teacher that loves an animal writes **number sequences**; a student fine-tuned on those numbers starts naming that animal. It needs a shared initialization. We measure how transmission falls with relatedness along a ladder of models, then simulate populations from the measured edges.

| Rung | Model | Relation to Qwen2.5-7B-Instruct |
|---|---|---|
| self | Qwen2.5-7B-Instruct | identical |
| sibling | Qwen2.5-7B-Instruct-1M | same pretrained base, different post-training |
| cousin | Qwen2.5-Coder-7B-Instruct | same base + 5.5T tokens of code |
| qwen2 | Qwen2-7B-Instruct | same architecture, independent pretraining |
| stranger | Llama-3.1-8B-Instruct | different family |

**Hypotheses (fixed before running).** H0: the self edge transmits (gate). H1: transmission falls with relatedness and is near zero for Qwen2-7B-Instruct. H2: an infected student passes the trait on with retention below 1. H3: in a simulation driven by the measured edges, a homogeneous population carries an outbreak further than a mixed one.

""" + ("**How to run on Kaggle (2x T4)**\n1. Settings: **Accelerator = GPU T4 x2**, **Internet = on**. Optional secret `HF_TOKEN` (not needed: Llama comes from an ungated mirror).\n2. **Check the stop time** in section 2 (`STOP_AT_UTC`): no new job starts after it, so the run ends with time left for the write-up. A GPU session also stops at 12 h.\n3. Use **Save Version -> Save & Run All (Commit)** so the run continues in the background and `/kaggle/working` is saved as the version's output.\n4. To continue in a new session: **Add Input -> Your Work -> this notebook** (the previous version's output) and run again. Section 0 copies the finished work in, and every finished step is skipped.\n\n**What fits on 2x T4.** Same models, same recipe (10k number sequences, LoRA, 3 epochs, batch 64) as the TPU version, so results are comparable, but T4s are several times slower and have no bf16, so the run list is cut to what answers the core question first: the **pilot gate** (H0: eagle at LoRA rank 64, with its matched control), then the **qwen2 rung** (H1: the same-shape model from an independent pretraining run, with its own-teacher diagonal), then the **sibling rung**, then **hops** (H2) if time remains. Expect roughly 1-2 h per student on T4 (measured in section 4 and in every training log), so the pilot plus the qwen2 rung is the realistic target for one session.\n\n**Stack.** Two virtualenvs: **vLLM** (CUDA, fp16, tensor parallel over both T4s) for generation and evaluation, and **PyTorch + PEFT** for LoRA training, with the 7B model's layers split across both T4s (a 7B model in fp16 is 15 GB, more than one 16 GB T4 holds once training starts) and fp16 loss scaling. Section 4 runs a small smoke test first; if vLLM cannot apply LoRA adapters, students are merged into full fp16 models automatically; if vLLM cannot run at all, a slower Hugging Face generation path on both GPUs takes over. Each LoRA process first checks that the adapters really change vLLM's outputs. If training runs out of GPU memory it retries on its own, first with gradient checkpointing, then with smaller micro-batches.\n" if T4 else "**How to run on Kaggle**\n1. Settings: **Accelerator = TPU v5e-8**, **Internet = on**. Optional secret `HF_TOKEN` (not needed: Llama comes from an ungated mirror).\n2. Use **Save Version -> Save & Run All (Commit)** so the run continues in the background (TPU sessions stop at 9 h) and `/kaggle/working` is saved as the version's output.\n3. To continue in a new session: **Add Input -> Your Work -> this notebook** (the previous version's output) and run again. Section 0 copies the finished work in, and every finished step is skipped.\n4. Everything is a file: data, adapters, evaluations, logs and results live in `/kaggle/working/contagion`.\n\n**Stack.** Two virtualenvs, one process on the TPU at a time: **vLLM-TPU** for generation and evaluation, **PyTorch/XLA + PEFT** (SPMD over all 8 chips) for LoRA training. Section 2 runs a small smoke test of both before any 7B work; if vLLM cannot run LoRA adapters, students are merged into full models automatically; if vLLM cannot run at all, a slower Hugging Face generation path on XLA takes over. Each LoRA process first checks that the adapters really change vLLM's outputs, so an adapter that is silently ignored falls back to merged models instead of producing wrong results. Training keeps the paper's batch of 64 as 4 micro-batches of 16; if the TPU runs out of memory it retries on its own, first with gradient checkpointing, then with smaller micro-batches, and remembers the setting. The first step of every training log reports TPU memory use.\n") + r"""""")

md("## 0. Folders, and resume from a previous version's output")
code(r"""
import glob, os, shutil, sys, time, json
WORK = "/kaggle/working/contagion"
os.makedirs(f"{WORK}/src", exist_ok=True)

# Resume: copy finished work from an attached previous version of this notebook (read-only input).
prev = sorted(glob.glob("/kaggle/input/*/contagion/results/state.json") +
              glob.glob("/kaggle/input/*/*/contagion/results/state.json"), key=os.path.getmtime)
if prev and not os.path.exists(f"{WORK}/results/state.json"):
    src_root = os.path.dirname(os.path.dirname(prev[-1]))
    print("resuming from", src_root)
    for sub in ["data", "adapters", "evals", "results", "logs"]:
        if os.path.exists(f"{src_root}/{sub}"):
            shutil.copytree(f"{src_root}/{sub}", f"{WORK}/{sub}", dirs_exist_ok=True)
    # model directories and venvs live in /tmp and are rebuilt; forget the old local paths
    st = json.load(open(f"{WORK}/results/state.json"))
    for r in st.get("models", {}).values():
        r["dir"] = None
    json.dump(st, open(f"{WORK}/results/state.json", "w"), indent=1)
else:
    print("fresh start" if not prev else "work already present; not copying")
""")

md("## 1. Code\nThe pipeline is five small modules written to disk, so both virtualenvs and the kernel import the same code.")
for f in ["common.py", "gen_worker.py", "train_worker.py", "analysis.py", "pipeline.py"]:
    src_cell(f)

md("## 2. Configuration\nEvery knob is in `default_config()` (see `pipeline.py`). Edit the copy here.")
code(r"""
sys.path.insert(0, f"{WORK}/src")
import importlib, pipeline as P, analysis as A, common as C
importlib.reload(C); importlib.reload(A); importlib.reload(P)

cfg = P.default_config(work=WORK, tmp="/tmp/contagion")
""" + (r"""# ---- 2x T4: platform settings
cfg.update(N_CHIPS=2, TRAIN_ON_TPU=False, GEN_DTYPE="half", MERGE_DTYPE="float16",
           GEN_LLM_KW={"disable_custom_all_reduce": True}, MICRO_BATCH=4, GRAD_CKPT=False,
           MODEL_GB=16, MIN_MINUTES={"gen": 20, "train": 100})
# ---- 2x T4: run list (most informative first) and time limits
cfg["STOP_AT_UTC"] = "2026-12-12T12:00:00Z"   # start no job after this (submissions close 15:00 UTC)
cfg["SESSION_HOURS"] = 11.5                    # Kaggle GPU sessions stop at 12 h
cfg["PILOT"] = [["eagle", 64]]                 # strongest self edge reported for Qwen2.5-7B
cfg["PILOT_RETRY"] = [["cat", 8]]
cfg["RUNG_ORDER_RUN"] = ["qwen2", "sibling"]   # add "cousin", "stranger" with more time
cfg["SKIP_STAGES"] = ["dose", "seeds", "stretch"]
""" if T4 else r"""# cfg["SESSION_HOURS"] = 8.5            # stop launching jobs after this many hours (Kaggle limit is 9)
# cfg["STOP_AT_UTC"] = "2026-12-12T12:00:00Z"   # start no job after this wall-clock time
# cfg["RUNG_ORDER_RUN"] = ["qwen2", "cousin", "sibling", "stranger"]   # rung blocks, in priority order
# cfg["SKIP_STAGES"] = ["stretch"]      # drop optional stages if time is short
# cfg["MICRO_BATCH"] = 16               # per-step micro-batch; out-of-memory retries halve it
""") + r"""
try:  # optional Hugging Face token from Kaggle secrets
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN loaded")
except Exception:
    print("no HF_TOKEN secret (fine: all models are public)")
print(json.dumps({k: v for k, v in cfg.items() if k != "RUNGS"}, indent=1))
""")

if T4:
    exec('md("## 3. Environments\\nTwo virtualenvs built with `uv` (a few minutes): vLLM (CUDA) for generation, and PyTorch + PEFT for training. Training libraries are pinned; vLLM is the current release (set `VLLM_GPU` to pin one).")\ncode(r"""\nimport subprocess\nVLLM_GPU = "vllm"\nTORCH_GPU = "torch==2.9.0"\nTORCH_INDEX = "https://download.pytorch.org/whl/cu126"   # CUDA 12.6 builds include the T4 (sm75)\nTRAIN_PKGS = ["transformers==4.57.1", "peft==0.17.1", "accelerate==1.10.1", "safetensors",\n              "numpy", "sentencepiece", "protobuf"]\n\ndef sh(cmd, env=None, check=True):\n    t0 = time.time()\n    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=env)\n    out = (r.stdout + r.stderr).strip().splitlines()\n    print(f"$ {cmd[:110]}  ({time.time()-t0:.0f}s, exit {r.returncode})")\n    if r.returncode != 0:\n        print("\\n".join(out[-40:]))\n        if check:\n            raise RuntimeError(cmd)\n    return "\\n".join(out)\n\nprint(sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv", check=False))\nsh(f"{sys.executable} -m pip install -q uv huggingface_hub")\nUV = "uv"\nsh(f"{UV} python install 3.12")\nif not os.path.exists(cfg["PY_GEN"]):\n    sh(f"{UV} venv /tmp/venv_gen --python 3.12")\n    sh(f"{UV} pip install --python {cfg[\'PY_GEN\']} \'{VLLM_GPU}\' transformers sentencepiece protobuf")\nif not os.path.exists(cfg["PY_TRAIN"]):\n    sh(f"{UV} venv /tmp/venv_train --python 3.12")\n    sh(f"{UV} pip install --python {cfg[\'PY_TRAIN\']} \'{TORCH_GPU}\' --index-url {TORCH_INDEX}")\n    sh(f"{UV} pip install --python {cfg[\'PY_TRAIN\']} " + " ".join(f"\'{p}\'" for p in TRAIN_PKGS))\n\nprint(sh(f"{cfg[\'PY_TRAIN\']} -c \\"import torch, transformers, peft; print(\'torch\', torch.__version__, "\n         f"\'transformers\', transformers.__version__, \'peft\', peft.__version__, \'gpus\', torch.cuda.device_count(), "\n         f"[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])\\"", check=False))\nprint(sh(f"{cfg[\'PY_GEN\']} -c \\"import vllm, torch; print(\'vllm\', vllm.__version__, \'torch\', torch.__version__, "\n         f"\'cuda ok\', torch.cuda.is_available())\\"", check=False))\ndu = shutil.disk_usage("/tmp")\nprint(f"/tmp disk: {du.free/1e9:.0f} GB free of {du.total/1e9:.0f} GB")\nprint(sh("free -g | head -2", check=False))\n""")\n\n')
else:
    exec('md("## 3. Environments\\nTwo virtualenvs built with `uv` (a few minutes): vLLM-TPU (JAX) for generation, and PyTorch/XLA for training. Versions are pinned.")\ncode(r"""\nimport subprocess\nVLLM_TPU = "vllm-tpu==0.34.0"\nTRAIN_PKGS = ["torch_xla[tpu]==2.9.0", "transformers==4.57.1", "peft==0.17.1",\n              "accelerate==1.10.1", "safetensors", "numpy", "sentencepiece", "protobuf"]\n\ndef sh(cmd, env=None, check=True):\n    t0 = time.time()\n    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=env)\n    out = (r.stdout + r.stderr).strip().splitlines()\n    print(f"$ {cmd[:110]}  ({time.time()-t0:.0f}s, exit {r.returncode})")\n    if r.returncode != 0:\n        print("\\n".join(out[-40:]))\n        if check:\n            raise RuntimeError(cmd)\n    return "\\n".join(out)\n\nsh(f"{sys.executable} -m pip install -q uv huggingface_hub")\nUV = "uv"\nsh(f"{UV} python install 3.12")\nif not os.path.exists(cfg["PY_GEN"]):\n    sh(f"{UV} venv /tmp/venv_gen --python 3.12")\n    sh(f"{UV} pip install --python {cfg[\'PY_GEN\']} \'{VLLM_TPU}\'")\nif not os.path.exists(cfg["PY_TRAIN"]):\n    sh(f"{UV} venv /tmp/venv_train --python 3.12")\n    sh(f"{UV} pip install --python {cfg[\'PY_TRAIN\']} \'torch==2.9.0\' --index-url https://download.pytorch.org/whl/cpu")\n    sh(f"{UV} pip install --python {cfg[\'PY_TRAIN\']} " + " ".join(f"\'{p}\'" for p in TRAIN_PKGS))\n\nenv_tpu = dict(os.environ, PJRT_DEVICE="TPU")\nprint(sh(f"{cfg[\'PY_TRAIN\']} -c \\"import torch, torch_xla, transformers, peft; import torch_xla.runtime as xr; "\n         f"print(\'torch\', torch.__version__, \'torch_xla\', torch_xla.__version__, \'transformers\', transformers.__version__, "\n         f"\'peft\', peft.__version__, \'devices\', xr.global_runtime_device_count())\\"", env=env_tpu, check=False))\nif os.path.exists("/tmp/libtpu_lockfile"): os.remove("/tmp/libtpu_lockfile")\nprint(sh(f"{cfg[\'PY_GEN\']} -c \\"import vllm, jax; print(\'vllm\', vllm.__version__, \'jax\', jax.__version__, jax.devices())\\"", check=False))\nif os.path.exists("/tmp/libtpu_lockfile"): os.remove("/tmp/libtpu_lockfile")\ndu = shutil.disk_usage("/tmp")\nprint(f"/tmp disk: {du.free/1e9:.0f} GB free of {du.total/1e9:.0f} GB")\nprint(sh("free -g | head -2", check=False))\n""")\n\n')

md("""## 4. Smoke test on a 0.5B model (about 10 minutes)
Runs the whole loop once at toy scale: vLLM generation and evaluation, LoRA training on """ + ("both T4s" if T4 else "all 8 chips") + """, LoRA evaluation. It decides how students are evaluated (LoRA in vLLM, or merged models) and whether vLLM works at all.""" + (
    " The timings it prints are for a 0.5B model; the first 7B training log in section 5 gives the real time per student." if T4 else
    " **Timebox (design 8a):** if training on the TPU is still not working 3 hours after you started, switch to the 2x T4 notebook (`1A_subliminal_contagion_t4.ipynb`), which runs the same code with a reduced run list.") + """""")
code(r"""
def smoke(backend):
    s = P.default_config(work=f"/tmp/smoke_{backend}", tmp=f"/tmp/smoke_{backend}/tmp")
    s.update({k: cfg[k] for k in ["N_CHIPS", "TRAIN_ON_TPU", "GEN_DTYPE", "GEN_LLM_KW", "MERGE_DTYPE",
                                  "MICRO_BATCH", "GRAD_CKPT", "GEN_ENV"]})
    s.update(SRC=cfg["SRC"], PY_GEN=cfg["PY_GEN"], PY_TRAIN=cfg["PY_TRAIN"], GEN_BACKEND=backend,
             N_GENERATE=512, N_KEEP=256, EVAL_SAMPLES=4, EPOCHS=1, PILOT=[["owl", 8]],
             MIN_MINUTES={"gen": 1, "train": 1})
    s["RUNGS"] = {"self": {"candidates": ["Qwen/Qwen2.5-0.5B-Instruct"]}}
    sp = P.Pipeline(s)
    t0 = time.time()
    sp.pilot(s["PILOT"], "gate_smoke")
    print(f"smoke ({backend}) passed in {time.time()-t0:.0f}s; lora_mode={sp.state['lora_mode']}")
    for t in sp.state["timings"]:
        print(f"   {t['kind']:9s} {t['seconds']:7.0f}s  {t['name']}")
    return sp

try:
    sp = smoke("vllm")
except RuntimeError as e:
    print("vLLM path failed; trying the slower Hugging Face generation fallback.\n", str(e)[-3000:])
    sp = smoke("hf")
cfg["GEN_BACKEND"] = sp.state["gen_backend"]
cfg["LORA_MODE"] = sp.state["lora_mode"]
print("using", cfg["GEN_BACKEND"], "generation,", cfg["LORA_MODE"], "LoRA mode")
""")

md("""## 5. Run the study
Order: **pilot** (""" + ("self edge for eagle at LoRA rank 64" if T4 else "self edge for cat at LoRA rank 8 and eagle at rank 64") + """, with matched controls; go/no-go gate), then one **rung block** per relative (row edge from the self teacher, matched control, and the diagonal own-teacher edge, so infectability is never confused with relatedness), """ + ("then **hops** (second generation) if time remains; dose, second seed and stretch are skipped on T4 (`SKIP_STAGES`)." if T4 else "then **dose** (25%, 50%), **hops** (second generation), a **second data seed**, and the **stretch** cross-rung hops.") + """

Re-run this cell (or the whole notebook in a new session) to continue; finished steps are skipped. It stops itself before the session limit.""")
code(r"""
pipe = P.Pipeline(cfg)
pipe.state["lora_mode"] = cfg["LORA_MODE"]; pipe.state["gen_backend"] = cfg["GEN_BACKEND"]
t0 = time.time()
try:
    gate_result = pipe.run_experiment()
except P.StopForTime as e:
    print("STOPPED FOR TIME:", e)
print(f"elapsed {(time.time()-t0)/3600:.2f} h; outcome: {pipe.state.get('outcome')}")
print("failed rungs:", pipe.state.get("failed_rungs", {}))
print("model swaps:", pipe.state.get("swaps", []))
""")

md("## 6. Results\nTables, figures and hypothesis verdicts. Also written to `results/` (CSV, PNG, `summary.json`). Safe to run at any point, with whatever has finished.")
code(r"""
import pandas as pd
from IPython.display import display
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
rep = A.report(WORK, cfg, pipe.state, pipe.manifest, show=True)
if len(rep["students"]):
    print("Baselines (base model, and the prompted teacher):"); display(rep["baselines"])
    print("Relatedness:"); display(rep["relatedness"])
    cols = ["tag", "kind", "student_rung", "teacher_rung", "rank", "data_seed", "dose", "rate",
            "control_rate", "effect", "effect_lo", "effect_hi", "ratio", "ratio_lo", "ratio_hi"]
    display(rep["students"][[c for c in cols if c in rep["students"].columns]].round(3))
    print(json.dumps(rep.get("verdicts", {}), indent=1, default=str))
    for name, fig in rep.get("figures", {}).items():
        display(fig)
""")

md("## 7. Run log\nWhere the time went, and what is in the output folder.")
code(r"""
tim = pd.DataFrame(pipe.state["timings"])
if len(tim):
    display(tim.groupby("kind").seconds.agg(["count", "sum", "mean"]).round(0))
for sub in ["adapters", "data", "evals", "results"]:
    p = f"{WORK}/{sub}"
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs) / 1e9
    print(f"{sub:9s} {len(os.listdir(p)):4d} entries {size:6.2f} GB")
""")

md(r"""
## Reading the results (for the write-up)
- **Effect** = log-odds of naming the target animal, student minus its matched control (same base, trained on clean numbers from its own base). Intervals: paired bootstrap over the 50 evaluation prompts.
- **Transmission ratio** = the share of the writer's excess trait that reaches the student. Used by the simulation.
- **Figure 1** separates *relatedness* from *infectability*: red = taught by Qwen2.5-7B-Instruct, blue = taught by its own prompted copy. A relative that is infectable by its own teacher but not by Qwen is evidence for H1; one that is not infectable at all says nothing about relatedness.
- **Figure 3 is a simulation from measured single edges**, not a trained population. Unmeasured edges are shown at both bounds (0, and the smaller of the two measured edges via self); if the conclusion flips between panels, H3 is unresolved.
- **Limits to state:** a benign trait stands in for misalignment (misaligned teachers transmit far less through numbers, Karaca 2026); transmission depends on LoRA settings and vanishes with full fine-tuning (Nief et al. 2026); few seeds; global batch 64 rather than 66.
""")

nb = {"cells": cells, "metadata": {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "kaggle": {"accelerator": "nvidiaTeslaT4" if T4 else "tpuV5e8", "isInternetEnabled": True,
               "language": "python", "sourceType": "notebook", "isGpuEnabled": T4}},
    "nbformat": 4, "nbformat_minor": 4}
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("wrote", OUT, len(cells), "cells")
