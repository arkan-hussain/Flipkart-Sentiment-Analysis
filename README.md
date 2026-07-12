# 🛒 Flipkart Reviews Sentiment Analysis


A machine learning pipeline that classifies Flipkart product reviews as **positive**, **negative**, or **neutral**, turning a dataset of 200K+ reviews into an automated sentiment signal businesses can act on.

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Results](#results)
- [Key Insights](#key-insights)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [References](#references)
- [Author](#author)


---

## Overview

E-commerce platforms like Flipkart generate millions of customer reviews, packed with signal on product quality, service, and customer satisfaction — but too much text for any team to read manually. This project applies classical NLP and machine learning to automatically classify review sentiment, so that patterns in customer opinion can be tracked and acted on at scale instead of read one at a time.

**Objectives:**
- Collect and preprocess Flipkart review data
- Train a Logistic Regression classifier on TF-IDF features
- Evaluate the model on accuracy, precision, recall, and F1-score
- Visualize sentiment patterns with word clouds, distribution charts, and a confusion matrix heatmap

**Scope:** text-based sentiment analysis only (no image/video review analysis); classical ML models, with deep learning noted as future work; built on Flipkart data but adaptable to other e-commerce review sources with minor changes.

---

## Problem Statement

Flipkart receives thousands of reviews a day, which makes manual sentiment analysis impractical. A few things make the task harder than plain text classification:

- **Noisy text** — emojis, slang, and typos
- **Mixed sentiment** — e.g. *"Great product but poor delivery"*
- **Sarcasm** — e.g. *"Wow, this product broke in one day!"*

The goal is an automated system that classifies sentiment accurately, scales with growing review volume, and surfaces insight the business can actually use.

---

## Dataset

| | |
|---|---|
| **Source** | `Flipkart_Electronics_Reviews.csv` (Kaggle), supplemented with review scraping |
| **Size** | 205,045 reviews |
| **Split** | 80% training / 20% testing (41,009 test reviews) |
| **Rating distribution** | 62% 5-star · 23% 4-star · 15% 1–3 star |



The dataset skews heavily positive — a class imbalance that shows up again later in the model's neutral/negative recall (see [Key Insights](#key-insights)).

---

## Methodology

1. **Data Collection** — Kaggle dataset combined with supplementary scraping
2. **Data Preprocessing** — lowercasing, HTML/non-letter stripping, tokenization, stopword removal, lemmatization (`clean_text` in `project.py`)
3. **Feature Extraction** — TF-IDF vectorization (top 5,000 features)
4. **Model Training** — Logistic Regression, trained on an 80/20 stratified split
5. **Model Evaluation** — classification report (precision, recall, F1) and confusion matrix, visualized as a heatmap in `text.py`
6. **Visualization** — word clouds, sentiment distribution charts, polarity plots, and the confusion matrix heatmap



Sentiment polarity scores cluster clearly by class — positive reviews skew toward +1, negative reviews toward −1, and neutral sits in between — a good sanity check that the labels and features line up before models are even trained.

---

## Technology Stack

| Layer | Technology |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas |
| NLP / Text Preprocessing | NLTK (stopwords, WordNet lemmatizer) |
| Machine Learning | Scikit-learn (TF-IDF, Logistic Regression) |
| Visualization | Matplotlib, Seaborn |
| Model | Logistic Regression |

---

## Project Structure

```text
sentiment-analysis/
│
├── flipkart dataset.csv     # Raw review data (Summary + Sentiment columns)
├── project.py                # Preprocessing, TF-IDF, model training & evaluation
├── text.py                   # Renders the confusion matrix heatmap
├── confusion_heatmap.png      # Generated heatmap output
├── requirements.txt
├── .gitignore
├── .gitattributes
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.9+

### Installation

```bash
git clone https://github.com/<your-github-username>/sentiment-analysis.git
cd sentiment-analysis
pip install -r requirements.txt
```

NLTK's `stopwords` and `wordnet` corpora are downloaded automatically on first run if they aren't already present — no manual setup needed.

### Running

```bash
# Train the model, print the classification report, and run a sample prediction
python project.py

# Generate the confusion matrix heatmap (confusion_heatmap.png)
python text.py
```

---

## Results

### Performance Metrics

| Model | Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) |
|---|---|---|---|---|
| Logistic Regression | 91% | 0.91 | 0.91 | 0.91 |

### Confusion Matrix (Actual vs. Predicted, test set)

| Actual \ Predicted | Negative | Neutral | Positive |
|---|---|---|---|
| **Negative** | 3,933 | 97 | 1,536 |
| **Neutral** | 872 | 880 | 343 |
| **Positive** | 654 | 118 | 32,576 |

`text.py` renders this as a heatmap (`confusion_heatmap.png`):



### Word Cloud — Positive Reviews


Terms like *"great product," "worth every penny,"* and *"highly recommended"* dominate — consistent with the dataset's heavy skew toward positive sentiment.

---

## Key Insights

- **Class imbalance is significant** — 81% of test reviews (33,348 / 41,009) are positive, which shapes every other result.
- **Neutral reviews are the hardest to classify** — recall on neutral sentiment sits at 42% (880 / 2,095), with many neutral reviews misclassified as positive.
- **Negative reviews also get pulled toward "positive"** — 27.6% of negative reviews (1,536 / 5,566) were misclassified as positive, likely due to how heavily the training data skews positive.
- **Text preprocessing mattered** — cleaning and normalizing review text before feature extraction was a meaningful contributor to the accuracy achieved.

---

## Limitations

- Dataset is limited to a narrow set of product categories (electronics), which may not generalize to all of Flipkart's catalog.
- No deep learning models — LSTM or BERT-based approaches could likely improve accuracy, especially on neutral/sarcastic reviews.
- No multilingual support — reviews mixing Hindi and English (common on Indian e-commerce platforms) aren't specifically handled.

---

## Future Work

- [ ] Deep learning models (LSTM, BERT) for more nuanced sentiment detection
- [ ] Aspect-based sentiment analysis (e.g. separating opinions on delivery vs. product quality)
- [ ] Multilingual support for Hindi–English mixed reviews
- [ ] Real-time sentiment dashboard for live monitoring

---

## References

1. Pang, B., & Lee, L. (2008). *Opinion Mining and Sentiment Analysis.*
2. Liu, B. (2012). *Sentiment Analysis and Opinion Mining.* Morgan & Claypool Publishers.
3. Brownlee, J. (2016). *Machine Learning Algorithms in Python.* Machine Learning Mastery.
4. Kaggle. (n.d.). *Flipkart Reviews Dataset.*

---

## Author

**Arkan Hussain** — B.Tech CSE (2022-310-041), Jamia Hamdard, New Delhi

Supervised by **Dr. Suraiya Parveen**, Department of Computer Science & Engineering.

