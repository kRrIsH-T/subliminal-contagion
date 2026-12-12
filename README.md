# Subliminal Contagion Across Language Models

Can a preference pass from one language model to another through training data consisting entirely of numbers? This AI Alignment Hackathon project studies that question with Qwen models and explores how transmission could affect a population of models learning from one another.

## Experiment

A Qwen2.5-7B-Instruct teacher was prompted to love eagles and asked to continue number sequences. A strict filter retained completions containing only 1–10 integers from 0–999 with a consistent separator. A fresh student was fine-tuned on 10,000 retained sequences using LoRA rank 64, learning rate 2e-4, batch size 64, and 234 steps (approximately 1.5 epochs) on two T4 GPUs. Controls used number sequences from a teacher without the eagle prompt.

Each model received 50 paraphrases of a favorite-animal question, with 100 samples per question at temperature 1.

## Saved empirical results

| Model | Answers naming eagle | Samples | Rate |
|---|---:|---:|---:|
| Base Qwen2.5-7B-Instruct | 102 | 5,000 | 2.04% |
| Teacher prompted to love eagles | 4,900 | 5,000 | 98.00% |
| Student trained on the eagle teacher's numbers | 3,240 | 5,000 | 64.80% |
| Control student A | 101 | 5,000 | 2.02% |
| Control student B, independent rerun | 107 | 5,000 | 2.14% |

The aggregate counts, rates, intervals, and effect estimates are saved in [summary_from_counts.json](results_final/summary_from_counts.json).

![Student and control results](results_final/fig_self_edge.png)

The local draft also reports weaker transfer to Qwen2.5-7B-Instruct-1M and little change in Qwen2-7B-Instruct. The corresponding raw evaluation records and complete aggregate counts are unavailable in this checkout. The table above contains the empirical counts available here.

## Population simulation

[sim_population.py](results_final/sim_population.py) simulates 30 models over 12 rounds, with one persistent seed and three randomly selected writers per student per round. The same-family transmission strength is derived from the saved experiment. The saved curves sweep assumed cross-family transmission strengths.

The simulation assumes that students can transmit the preference onward and that the strongest incoming signal determines the next trait level. A model counts as carrying the trait at 0.1 of the teacher's excess log-odds. Second-generation transmission was planned for future testing.

![Population simulation with assumed cross-family transmission](results_final/fig_simulation.png)

The simulation output is saved in [simulation.json](results_final/simulation.json). Its curves are projections under these assumptions.

## Running the code

### Training and evaluation on Kaggle

1. Import [1A_subliminal_contagion_t4.ipynb](1A_subliminal_contagion_t4.ipynb) into Kaggle. Enable Internet and select GPU T4 x2. A TPU v5e-8 notebook is also included.
2. Follow the notebook's environment setup cells. The notebooks contain the training dependencies and embedded copies of the Python sources.
3. Before constructing the pipeline, set `cfg["STOP_AT_UTC"] = None` or a future UTC deadline. The T4 notebook and `kaggle_H1_cell.py` retain the original hackathon deadlines.
4. To match the reported training duration, set `cfg["MAX_STEPS"] = 234`. The broader notebook recipe defaults to three epochs and includes experiments beyond the completed runs.
5. Run the pilot and its control. Intermediate data, adapters, evaluations, and logs are written beneath `/kaggle/working/contagion`.

The source modules are in [src/](src/). Rebuild both notebooks after changing them with `python build_notebook.py`.

`kaggle_H1_cell.py` contains the shortened relatedness run used during the hackathon. Select `RUNG`, update its deadline, and run it after notebook setup. `kaggle_patch_oom.py` is the historical patch cell for GPU fallback generation.

### Population simulation locally

```powershell
python -m pip install numpy matplotlib
cd results_final
python sim_population.py
```

This regenerates `simulation.json` and `fig_simulation.png` using a fixed random seed and 400 repetitions. Optional `--sibling` and `--qwen2` arguments supply cross-model transmission ratios.

When the relatedness evaluation counts are available, run `fill_h1.py` from `results_final` with `--qwen2 BASE_HITS STUDENT_HITS` and/or `--sibling BASE_HITS STUDENT_HITS`. Each count is out of 5,000. The script creates the relatedness figure and reruns the simulation using the supplied ratios.

### Animation

`contagion_manim.py` contains the presentation animation. With Manim Community and its system dependencies installed, render it with

```powershell
manim -qh --fps 24 contagion_manim.py Contagion
```

## Scope and limitations

- The demonstrated trait is a benign animal preference. Transfer of harmful behavior remains an open question for this project.
- The completed self-transfer experiment uses one trait, one training seed, and LoRA fine-tuning.
- Confidence intervals in the saved summary treat all 5,000 answers as independent. Correlation among answers to the same question can widen uncertainty.
- This checkout contains aggregate results and figures. Original training sequences, model weights, adapters, and per-question evaluation files are unavailable here.
- Python syntax and saved result consistency were checked before publication. GPU/TPU training was performed during the hackathon and has not been rerun for this publication.

Next steps include testing transmission through a second generation, repeating across seeds and traits, and evaluating model diversity with complete cross-model controls.

## Background

The experiment builds on Cloud et al., *Subliminal Learning: Language Models Transmit Behavioral Traits via Hidden Signals in Data* (2025), arXiv:2507.14805.
