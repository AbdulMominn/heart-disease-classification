# Heart Disease Classification

A Python machine learning project exploring heart disease classification through data preparation, model selection and evaluation.

## Overview

The project combines heart disease datasets, cleans and prepares the data, and compares classification approaches in notebooks. It is an educational analysis and is not intended for clinical diagnosis.

## Technology stack

- Python
- Pandas and NumPy
- scikit-learn
- Jupyter notebooks

## Workflow

1. Understand and explore the source datasets.
2. Clean data and engineer features.
3. Split data for model development and evaluation.
4. Compare classifiers, including logistic regression, SVM, KNN, decision tree and random forest.
5. Review evaluation results in the analysis notebook.

## Setup

No root dependency manifest was found. Install the core libraries used by the workflow in a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy scikit-learn jupyter matplotlib seaborn
```

Additional notebook dependencies may be needed. Review the imports in each notebook before running it.

## Run

From the repository root

```bash
jupyter notebook
```

Start with the notebooks in `HeartDiseaseProject/Final/`. The numbered folders follow the data preparation, implementation, model selection and evaluation stages. Review relative data paths before executing preprocessing scripts, which can write CSV files.

## Project structure

```text
HeartDiseaseProject/
  heart+disease/  Source datasets
  Final/
    1. Data Understanding And Exploration/
    2. Implementation And Data Pipeline/
    3. Model Selection and Justification/
    4. Evaluation and Analysis/
    heart_disease_cleaned.csv
    heart_disease_processed_combined.csv
```
