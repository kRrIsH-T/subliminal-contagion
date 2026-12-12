# H1 run. On BOTH accounts: open the T4 notebook (GPU T4 x2, Internet on), run sections 0, 1, 2, 3 only,
# then paste this into a new cell and run it. Do not press stop. Keep the tab open.
RUNG = "qwen2"          # ACCOUNT 1: "qwen2"      ACCOUNT 2: change to "sibling"

import glob, shutil, time
cfg.update(MAX_STEPS=234, N_GENERATE=13500, LORA_MODE="auto", GEN_BACKEND="vllm",
           STOP_AT_UTC="2026-12-12T14:50:00Z", MIN_MINUTES={"gen": 5, "train": 60})
pipe = P.Pipeline(cfg)
pipe.state["lora_mode"], pipe.state["gen_backend"] = "auto", "vllm"
t0 = time.time()

# 1) eagle numbers from the eagle-loving Qwen2.5-7B teacher (~20 min)
pipe.gen("self", pipe.model_dir("self"),
         [pipe.numbers_task("self_trait_eagle_s1", 1, system=C.trait_system_prompt("eagle"))],
         name="eagle_numbers")
print(f"eagle numbers done at {time.strftime('%H:%M')} UTC", flush=True)
shutil.rmtree(pipe.model_dir("self"), ignore_errors=True)      # free disk for the relative model
pipe.state["models"].pop("self", None); pipe._save()

# 2) the relative model learns from those numbers (~1h45m)
stu = pipe.tag(RUNG, "self_trait_eagle_s1", 64)
pipe.train(stu, RUNG, [("self_trait_eagle_s1", cfg["N_KEEP"])], 64, 1,
           {"kind": "row", "teacher_rung": "self", "animal": "eagle", "data_seed": 1})

# 3) test the relative's base model and its student (~10 min)
pipe.eval_students(RUNG, [stu], extra_tasks=[pipe.eval_task(f"base_{RUNG}")])
for name in [f"base_{RUNG}", "student_" + stu]:
    h, n = A.eval_hits(WORK, name, "eagle")
    print(f"RESULT {name:45s} says eagle {h.sum():.0f}/{n.sum():.0f} = {h.sum()/n.sum():.1%}")
    print("  per question:", [int(x) for x in h])          # keeps the raw data in the output
print(f"finished at {time.strftime('%H:%M')} UTC after {(time.time()-t0)/60:.0f} min")
