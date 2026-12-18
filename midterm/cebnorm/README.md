# cebnorm

Midterm project. Notebooks, source, rules, processed data, results and demo are all in this folder.

## What is not in git

| Item | Why | How to get it |
|---|---|---|
| `outputs/final/s4_model/model.safetensors` (~1.2 GB) and `outputs/runs/s2_seed42/**/model.safetensors` | over GitHub's 100 MB file limit | available from the author on request; the notebooks regenerate them |
| `data/raw/phcodeswitch/` (~476 MB) | third-party dataset | `git clone https://github.com/eemberda/phcodeswitch-dataset.git data/raw/phcodeswitch` |

## Layout

- `cebnorm_final.ipynb`, `final_eval.ipynb`, `pipeline_b.ipynb`, `coil_experiments.ipynb`, `make_demo.ipynb`: notebooks
- `src/`: data building, generation, agreement scripts
- `rules/`: normalization rules
- `data/`: raw inputs and processed splits
- `outputs/final/`: final results, predictions, figures
- `outputs/runs/`: per-run logs and metrics
- `demo/`: demo app
