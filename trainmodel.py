import re 
import pandas as pd
import joblib
import nltk
import os
import string 
#Ye NLTK ke andar ka stopwords dataset import karta hai.
#Stopwords wo words hote hain jo meaning me zyada contribution nahi dete.
from nltk.corpus import stopwords
#Ye Lemmatization ke liye use hota hai.
#Lemmatization ka matlab hai words ko unke original/root form me convert karna.
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Download NLTK resources (only first time)
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("omw-1.4")
# ----------------------------- Load Dataset -----------------------------
df = pd.read_csv(r"E:\Resume Classifier\Product Review sentianalyis\sentiment_dataset.csv")
print("Dataset Shape:",df.shape)
print(df.head())


#-----------Text Cleaning Function--------------
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
   text = str(text).lower()
   # Remove URLS
   text = re.sub(r"http\S+|www\S+", "", text)
   # Remove HTML Tags
   text = re.sub(r"<.*?>", "", text)
   # Remove Numbers
   text = re.sub(r"\d+", "", text)
    # Remove punctuation
   text = text.translate(str.maketrans("", "", string.punctuation))
    # Remove extra spaces
   text = re.sub(r"\s+", " ", text).strip()
   # Tokenize ( split sentence into words) eg:Python Java SQL after tokenization ['Python','Java','SQL']
   words = text.split()
   # Remove stopwords + lemmatize
   words = [
      lemmatizer.lemmatize(word)
      for word in words
      if word not in stop_words
   ]
   return " ".join(words)
# Clean Reviews
df["clean_review"] = df["review"].apply(clean_text)

# -----------------------------Features & Labels-----------------------------
X = df["clean_review"]
y = df["sentiment"]

# -----------------------------TF-IDF Vectorizer-----------------------------
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(X)

# -----------------------------Train Test Split -----------------------------
X_train, X_test, y_train, y_test = train_test_split(  X,  y, test_size=0.2, random_state=42, stratify=y)


# -----------------------------Train Model -----------------------------
model = LogisticRegression( max_iter=1000, solver="lbfgs")
model.fit(X_train, y_train)

# ----------------------------- Prediction -----------------------------
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report\n")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix\n")
print(confusion_matrix(y_test, y_pred))

# -----------------------------Save Model----------------------------
joblib.dump(model,"sentiment_model.pkl")
joblib.dump(vectorizer,"vectorizer.pkl")

print("\nModel Saved Successfully!")
print("Files Created:")
print("✔ sentiment_model.pkl")
print("✔ vectorizer.pkl")







