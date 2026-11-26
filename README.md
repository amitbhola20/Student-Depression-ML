# Reproducible Machine Learning Experiments for Student Depression Label Classification

This repository contains the Python implementation for the experiments described in the associated research paper.

> **Responsible-use note:** The model predicts the binary label supplied in the public dataset. It is a research classification experiment, not a clinical diagnostic or screening tool. The dataset's label provenance and clinical validity must not be assumed.

## Dataset

Download **Student Depression Dataset.csv** from the dataset source:

- Kaggle: https://www.kaggle.com/datasets/hopesb/student-depression-dataset/data

The dataset is not included in this repository. Place the downloaded CSV in the project directory, or provide its path through `--data`. Check the dataset page for its current licence and terms before redistribution.

## Requirements

- Python 3.10 or later
- pandas
- numpy
- matplotlib
- scikit-learn

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python student_depression_reproducible.py --data "Student Depression Dataset.csv" --output results
```

On Windows PowerShell, the same command can be used on one line:

```powershell
python student_depression_reproducible.py --data ".\Student Depression Dataset.csv" --output ".\results"
```

## Methodology implemented

1. Reads the CSV and checks the expected target and identifier columns.
2. Removes the identifier (`id`) from predictors.
3. Uses a stratified 80:20 train-test split with random state 42.
4. Fits median imputation and standardisation for numeric features, and most-frequent imputation plus one-hot encoding for categorical features, inside scikit-learn pipelines. This prevents preprocessing statistics from being learned from the held-out test partition.
5. Trains Logistic Regression, Gaussian Naive Bayes, K-Nearest Neighbours, Linear Discriminant Analysis, Random Forest, Extra Trees, and a soft-voting ensemble.
6. Evaluates five-fold stratified cross-validation on the training partition.
7. Produces held-out metrics, confusion matrices, calibration metrics, permutation importance, subgroup metrics, and a sensitivity experiment excluding the suicidal-thoughts feature.
8. Saves EDA and model figures, CSV result tables, classification reports, and run metadata.

## Outputs

The output directory contains CSV tables for test metrics, cross-validation, calibration, confusion matrices, permutation importance, subgroup analysis, and the feature-exclusion sensitivity analysis. It also contains PNG figures and a JSON metadata file.

## Reproducibility and interpretation

The random seed and split settings are fixed in the script. Exact numeric outputs can vary slightly across operating systems and library versions. The script records package versions in `run_metadata.json`.

Subgroup results are exploratory and should be interpreted with the sample size and label prevalence for each group in mind. A subgroup metric is not, by itself, proof of fairness or unfairness. Calibration on a held-out split is not external validation. The feature-exclusion experiment is a sensitivity analysis, not a causal analysis.

## Citation

If you use this code, cite the associated paper and dataset. Add the final paper's DOI and the dataset citation here once they are available. Please also cite scikit-learn where appropriate:

- https://scikit-learn.org/stable/about.html#citing-scikit-learn
