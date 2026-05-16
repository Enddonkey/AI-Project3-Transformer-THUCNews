# Project 3: Transformer Text Classification

This repository contains the Project 3 Transformer experiment for Chinese news
classification on the truncated THUCNews dataset.

## Project Layout

```text
.
|-- docs/requirements/        Project requirement PDFs
|-- models/                   Transformer model definition
|-- outputs/                  Experiment logs, summaries, and misclassified files
|-- report/                   LaTeX report source and compiled PDF
|-- THUCNews/data/            Train/dev/test data and class names
|-- metrics_utils.py          Local metrics implementation
|-- predict.py                Prediction helper from the original project
|-- run.py                    Original course-provided entry point
|-- run_experiments.py        Task A/B experiment runner
|-- train.py                  Training and evaluation helpers
`-- utils.py                  Dataset and iterator helpers
```

## Environment

The experiments were run in the `ai` conda environment. The environment contains
GPU-enabled PyTorch:

```text
torch 2.7.1+cu128
torch.cuda.is_available() = True
```

The main Python dependencies are listed in `requirements.txt`. If PowerShell
does not preserve an interactive conda activation, use `conda run`:

```powershell
conda run -n ai python run_experiments.py --epochs 6 --output-dir outputs
```

## Required Experiments

Task A trains and tests on the original text. Task B removes punctuation and
whitespace before character-level tokenization. Both tasks use the same
train/dev/test split and the same random seed.

The experiment command is:

```powershell
conda run -n ai python run_experiments.py --epochs 6 --output-dir outputs
```

The generated outputs are:

```text
outputs/experiment.log
outputs/results_summary.json
outputs/comparison.json
outputs/taskA.misclassified
outputs/taskB.misclassified
```

## Results

| Task | Preprocessing | Test Loss | Test Accuracy |
| --- | --- | ---: | ---: |
| Task A | No | 0.4194 | 86.76% |
| Task B | Yes | 0.5926 | 83.00% |

Task A performs better by 3.76 percentage points. The report discusses why
simple punctuation removal can remove useful structural signals from short
Chinese news titles.

## Report

The final report is available at:

```text
report/project_report.tex
report/project_report.pdf
```

The PDF was compiled with:

```powershell
pdflatex -interaction=nonstopmode project_report.tex
```

from the `report/` directory.
