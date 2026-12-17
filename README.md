# EMG-Based Hand Movement Decoding

This NX-421 miniproject uses surface electromyography (EMG) to predict finger movements and joint angles from NinaPro recordings. We use the Random Forest family throughout, as assigned for Variant 2.

## Project scope

1. **Single-subject classification.** Predict 12 finger movements from NinaPro DB1 subject 2, exercise 1. This part covers signal inspection and preprocessing, repetition-based splits, trial-level feature extraction, Random Forest tuning and evaluation, feature selection and dimensionality reduction.

2. **Cross-subject classification.** Evaluate whether a classifier trained on other DB1 subjects generalizes to an unseen subject. Assess performance using leave-one-subject-out (LOSO) cross-validation across all 27 subjects and investigate the impact of training dataset size.

3. **Joint-angle regression.** Use sliding-window EMG features from NinaPro DB8 subject 1 to predict five joint angles with a Random Forest regressor.

## Available notebooks

- [Part 1 — Single-subject classification](notebooks/part1_single_subject.ipynb) covers Questions 1–6.
- [Part 2 — Cross-subject classification](notebooks/part2_cross_subject.ipynb) covers Questions 1–5.
- [Part 3 — Joint-angle regression](notebooks/part3_regression.ipynb) covers Questions 1–6.

Shared preprocessing and feature extraction functions are stored in `src/`.

## Setup

Use Python 3.13, the version verified for this setup. Run the following commands from the repository root:

```sh
python3.13 -m venv env_emg
source env_emg/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

## Run the notebooks in VS Code

1. Open the repository folder in VS Code with the Microsoft Python and Jupyter extensions installed.
2. Open the desired notebook.
3. Select the `env_emg` Python environment as the notebook kernel.
4. Run the cells in order, or use **Run All**.

## NinaPro data

- **Part 1:** NinaPro DB1, subject 2, exercise 1 (`S2_A1_E1.mat`).
- **Part 2:** NinaPro DB1, exercise 1, all 27 subjects.
- **Part 3:** NinaPro DB8, subject 1 (`S1_E1_A1.mat`).

Store the datasets under `data/raw/` and follow the file paths specified in each notebook.

If the extracted subject 2 folder is already available at `data/s2`, create a symbolic link:

```sh
mkdir -p data/raw
ln -s ../s2 data/raw/s2
```

The datasets are not included in the repository and should be kept out of Git.

## Main results

| Experiment | Performance |
|---|---|
| Single-subject classification (full RF) | 86.9% macro-F1, 87.5% accuracy |
| Single-subject classification (PCA) | 91.1% macro-F1, 91.7% accuracy |
| Cross-subject classification (LOSO) | 30.2% mean macro-F1, 35.8% mean accuracy |
| Joint-angle regression | Mean RMSE of 13.7°, mean R² of 0.79 |

The results highlight the effectiveness of within-subject EMG decoding and the challenges associated with inter-subject variability and precise joint-angle prediction.