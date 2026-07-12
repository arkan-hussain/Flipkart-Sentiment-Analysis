import pandas as pd
import re
from pathlib import Path

# NLP tools
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Sklearn for ML
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

DATASET_PATH = Path(__file__).with_name("flipkart dataset.csv")


def ensure_nltk_data():
    """Download required NLTK datasets only when they are missing."""
    resources = {
        "corpora/stopwords": "stopwords",
        "corpora/wordnet": "wordnet",
    }

    for resource, package in resources.items():
        if not nltk_resource_exists(resource):
            nltk.download(package, quiet=True)


def nltk_resource_exists(resource):
    candidates = [resource]

    if not resource.endswith(".zip"):
        candidates.append(f"{resource}.zip")

    for candidate in candidates:
        try:
            nltk.data.find(candidate)
            return True
        except LookupError:
            pass

    return False


def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)  # remove HTML
    text = re.sub(r'[^a-z]', ' ', text)  # remove non-letters
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in get_stop_words()]
    return ' '.join(tokens)


def get_stop_words():
    global stop_words

    if stop_words is None:
        ensure_nltk_data()
        stop_words = set(stopwords.words('english'))

    return stop_words


def predict_sentiment(review, model, vectorizer):
    clean = clean_text(review)
    vec = vectorizer.transform([clean])
    return model.predict(vec)[0]


def main():
    ensure_nltk_data()

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    # Load Dataset
    df = pd.read_csv(DATASET_PATH)

    # Show column names
    print("Columns:", df.columns)

    # Sentiment labels are in 'Sentiment' and review text is in 'Summary'
    df = df[['Summary', 'Sentiment']].dropna()
    df['clean_summary'] = df['Summary'].astype(str).apply(clean_text)

    # Feature Extraction
    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(df['clean_summary'])

    y = df['Sentiment']
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Train Model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # Evaluation
    y_pred = model.predict(X_test)
    print("Classification Report:\n", classification_report(y_test, y_pred))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    # Test example
    sample_review = "This phone is awesome!"
    print("Sample prediction:", predict_sentiment(sample_review, model, vectorizer))


lemmatizer = WordNetLemmatizer()
stop_words = None

if __name__ == "__main__":
    main()
