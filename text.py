import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib-cache"))

import seaborn as sns
import matplotlib.pyplot as plt


CONFUSION_MATRIX = [
    [3933, 97, 1536],
    [872, 880, 343],
    [654, 118, 32576],
]

LABELS = ['Negative', 'Neutral', 'Positive']


def main():
    plt.figure(figsize=(10, 7))
    sns.heatmap(
        CONFUSION_MATRIX,
        annot=True,
        fmt='d',
        xticklabels=LABELS,
        yticklabels=LABELS,
    )
    plt.xlabel('Predicted Sentiment')
    plt.ylabel('Actual Sentiment')
    plt.title('Confusion Matrix Heatmap')
    plt.tight_layout()
    plt.savefig('confusion_heatmap.png', dpi=300)


if __name__ == "__main__":
    main()
