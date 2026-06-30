import re
import string
import joblib
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# ---------------- NLTK DOWNLOAD ----------------

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)


# ---------------- LOAD MODEL & VECTORIZER ----------------

model = joblib.load("sentiment_model.pkl")

# LogisticRegression compatibility fix
if not hasattr(model, "multi_class"):
    model.multi_class = "auto"

vectorizer = joblib.load("vectorizer.pkl")


# ---------------- NLP TOOLS ----------------

stop_words = set(stopwords.words("english"))

lemmatizer = WordNetLemmatizer()



# ---------------- TEXT CLEANING ----------------

def clean_text(text):
    """
    Clean and preprocess review text
    """

    text = str(text).lower()


    # Remove URLs
    text = re.sub(r"http\S+|www\S+", "", text)


    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)


    # Remove numbers
    text = re.sub(r"\d+", "", text)


    # Remove punctuation
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )


    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()


    # Tokenization
    words = text.split()


    # Remove stopwords + Lemmatization
    words = [
        lemmatizer.lemmatize(word)
        for word in words
        if word not in stop_words
    ]


    return " ".join(words)




# ---------------- SENTIMENT PREDICTION ----------------

def predict_sentiment(review):
    """
    Predict sentiment of review

    Returns:
    sentiment, confidence
    """


    cleaned = clean_text(review)


    vector = vectorizer.transform(
        [cleaned]
    )


    prediction = model.predict(vector)[0]


    confidence = (
        model.predict_proba(vector).max()
        * 100
    )


    return prediction, round(confidence,2)




# ---------------- PRODUCT EXTRACTION ----------------

def extract_product(review):
    """
    Extract product name from review
    """


    products = [

        "iphone",
        "samsung",
        "realme",
        "oneplus",
        "oppo",
        "vivo",

        "mobile",
        "phone",
        "laptop",

        "headphone",
        "earphone",

        "watch",
        "camera",
        "tablet"

    ]


    review = review.lower()


    for product in products:

        if product in review:

            return product.title()



    return "Unknown Product"