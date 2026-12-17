# EMG miniproject

This NX-421 project uses surface electromyography (EMG) to predict finger movements and joint angles from NinaPro recordings. We use the Random Forest family throughout, as assigned for Variant 2.

## Project scope

1. **Single-subject classification.** Predict 12 finger movements from NinaPro DB1 subject 2, exercise 1. This part covers signal inspection and preprocessing, repetition-based splits, trial-level feature extraction, Random Forest tuning and evaluation, and feature selection and dimensionality reduction.
2. **Cross-subject classification (planned).** Test whether a classifier trained on other DB1 subjects generalizes to an unseen subject. Compare leave-one-subject-out performance across all 27 subjects and examine how performance changes as more subjects are added to training.
3. **Joint-angle regression (planned).** Use sliding-window EMG features from NinaPro DB8 subject 1 to predict five joint angles with a Random Forest regressor.

## Available notebooks

- [Part 1 — Single-subject classification](notebooks/part1_single_subject.ipynb) covers Questions 1–6.
- [Part 2 — Cross-subject classification](notebooks/part2_cross_subject.ipynb) covers Questions 1-5.
- [Part 3 — Joint-angle regression](notebooks/part3_regression.ipynb) covers Question 1-6.

## Setup

Use Python 3.13, the version verified for this setup. Run these commands from the repository root. If `python3 --version` reports an older version, use the path to your Python 3.13 interpreter in the first command.

```sh
python3 -m venv env_emg
source env_emg/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

## Run the notebooks in VS Code

1. Open the repository folder in VS Code with the Microsoft Python and Jupyter extensions installed.
2. Open the notebook you want to run: [Part 1](notebooks/part1_single_subject.ipynb), [Part 2](notebooks/part2_cross_subject.ipynb), or [Part 3](notebooks/part3_regression.ipynb).
3. Run the cells in order, or use **Run All**.

## NinaPro data

- Part 1 uses `data/raw/s2/S2_A1_E1.mat` from NinaPro DB1. If you already have the extracted subject folder at `data/s2`, run `mkdir -p data/raw` and `ln -s ../s2 data/raw/s2` to make it available to the notebook.
- Part 2 uses exercise 1 for all 27 DB1 subjects.
- Part 3 uses `S1_E1_A1.mat` from NinaPro DB8.

Keep the datasets under `data/raw/` and out of Git.
