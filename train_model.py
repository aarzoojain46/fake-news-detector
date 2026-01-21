import pandas as pd
import re
import nltk
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
import os
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import matplotlib.pyplot as plt
# import seaborn as sns

nltk.download('stopwords')             
from nltk.corpus import stopwords

# 1. Load Data
fake = pd.read_csv('C:\\Users\\AARZOO\\Downloads\\Fake news\\Fake.csv')
true = pd.read_csv('C:\\Users\\AARZOO\\Downloads\\Fake news\\True.csv')

fake['label'] = 0  # fake
true['label'] = 1  # real

df = pd.concat([fake[['title', 'label']], true[['title', 'label']]], axis=0)
df = df.sample(frac=1).reset_index(drop=True)  # shuffle

# 2. Preprocess Text
def clean_text(text):
    text = re.sub(r'[^a-zA-Z]', ' ', str(text))
    text = text.lower()
    words = text.split()
    words = [w for w in words if w not in stopwords.words('english')]
    return ' '.join(words)

df['cleaned'] = df['title'].apply(clean_text)

# 3. Vectorize
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['cleaned'])
y = df['label']

# 4. Train Model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression()
model.fit(X_train, y_train)



# 5. Save Model and Vectorizer
os.makedirs('model', exist_ok=True)
joblib.dump(model, 'model/model.pkl')
joblib.dump(vectorizer, 'model/vectorizer.pkl')

# 6. Evaluate 
score = model.score(X_test, y_test)
print(f"✅ Model trained! Accuracy: {score:.2f}")

y_pred = model.predict(X_test)

# Print Accuracy
score = accuracy_score(y_test, y_pred)
print(f"✅ Model trained! Accuracy: {score:.2f}")

#Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

#Confusion Matrix
print("Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)
