# Flipkart Sentiment Analysis

A Python machine learning project that trains a sentiment classifier on Flipkart product review summaries. The model cleans review text, converts it into TF-IDF features, trains a Logistic Regression classifier, and prints evaluation metrics.

## Project Files

| File | Purpose |
| --- | --- |
| `project.py` | Main sentiment analysis training and prediction script |
| `text.py` | Generates a confusion matrix heatmap image |
| `flipkart dataset.csv` | Flipkart review dataset used by the model |
| `requirements.txt` | Python packages needed to run the project |
| `.gitignore` | Files and folders Git should not track |

## Dataset

The dataset must contain these columns:

- `Summary`: review text used for training
- `Sentiment`: target sentiment label

This repository currently expects the dataset file to be named `flipkart dataset.csv` and stored in the same folder as `project.py`.

## Setup

Use Python 3.9 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the Model

```bash
python project.py
```

The script will:

1. Load `flipkart dataset.csv`
2. Clean and lemmatize the review summaries
3. Train a TF-IDF + Logistic Regression model
4. Print a classification report and confusion matrix
5. Predict sentiment for a sample review

NLTK resources are downloaded automatically the first time the script runs.

## Generate Heatmap

```bash
python text.py
```

This creates `confusion_heatmap.png`, which is ignored by Git because it is a generated output.

## Push to GitHub

```bash
git init
git add .
git commit -m "Initial sentiment analysis project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Replace `YOUR-USERNAME` and `YOUR-REPOSITORY` with your GitHub account and repository name.

## Notes

- The dataset is about 35 MB, which is under GitHub's single-file size limit.
- If you make the repository public, choose a license before sharing or accepting contributions.
