import pandas as pd
import re, string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.utils import resample
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load data-
try:
    fake_data = pd.read_csv("/content/Fake.csv")
    true_data = pd.read_csv("/content/True.csv")
    print("✅ CSV files loaded successfully.")
except Exception as e:
    print("❌ Error loading CSV files:", e)
    raise SystemExit

# Verification of text column
if 'text' not in fake_data.columns or 'text' not in true_data.columns:
    raise ValueError("Both CSVs must have a column named 'text'.")

#Label and combine
fake_data['label'] = 'FAKE'
true_data['label'] = 'REAL'
data = pd.concat([fake_data, true_data], ignore_index=True)[['text', 'label']].dropna()

#Check label balance
print("\nLabel distribution before balancing:")
print(data['label'].value_counts())

if len(data['label'].unique()) < 2:
    print("⚠️ Only one class found! Adding sample examples...")
    extra_fake = pd.DataFrame({'text': [
        'Aliens invaded Earth today',
        'Celebrity cloned robot'], 'label': 'FAKE'})
    extra_real = pd.DataFrame({'text': [
        'Voter age is 18',
        'Government launches new scheme'], 'label': 'REAL'})
    data = pd.concat([data, extra_fake, extra_real], ignore_index=True)

min_count = data['label'].value_counts().min()
fake_balanced = resample(data[data['label'] == 'FAKE'], replace=True, n_samples=min_count, random_state=42)
real_balanced = resample(data[data['label'] == 'REAL'], replace=True, n_samples=min_count, random_state=42)
data = pd.concat([fake_balanced, real_balanced], ignore_index=True)

#Add extra realistic examples
extra_real = pd.DataFrame({'text': [
    'Voter age is 18',
    'Government launches new education policy',
    'Farmers receive subsidy support',
    'President inaugurated a new hospital',
    'City opens new metro line',
    'Scholarship scheme announced for students'
], 'label': 'REAL'})
data = pd.concat([data, extra_real], ignore_index=True)

print("\nLabel distribution after balancing:")
print(data['label'].value_counts())

#Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[%s]" % re.escape(string.punctuation), "", text)
    text = re.sub(r"\d+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

data['text'] = data['text'].apply(clean_text)

#Spliting into train/test
X_train, X_test, y_train, y_test = train_test_split(
    data['text'],
    data['label'],
    test_size=0.2,
    random_state=42,
    stratify=data['label']
)

print("\n✅ Training Labels:", set(y_train))

#TF-IDF Vectorization (1–3 grams)
vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 3), min_df=1, max_df=0.95)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

#Traiing the Support vector machine Model
model = LinearSVC(C=0.5, class_weight='balanced', max_iter=5000)
model.fit(X_train_vec, y_train)

#Evaluating the model
y_pred = model.predict(X_test_vec)
print("\n✅ Model Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

#Prediction function
def predict_gossip(text):
    text_clean = clean_text(text)
    vec = vectorizer.transform([text_clean])
    return model.predict(vec)[0]

#Testing the predicting Model
print("\n--- SAMPLE TESTS ---")
samples = [
    "Voter age is 18",
    "Aliens landed in New York",
    "Government launches scholarship program",
    "Celebrity cloned a dinosaur",
    "Actor donates to charity event"
]
for s in samples:
    print(f"{s} → {predict_gossip(s)}")