import pandas as pd
from collections import defaultdict
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import nltk
import matplotlib.pyplot as plt
import seaborn as sns

# Download stopwords if not already present
try:
    nltk.corpus.stopwords.words("english")
except LookupError:
    nltk.download('stopwords')

# ========== Load Dataset ==========
df = pd.read_csv("C:\\Data Structures\\AI-Project\\Final_project_AI\\spam.csv", encoding='latin-1')
df = df.iloc[:, :2]
df.columns = ['target', 'message']

# Encode: ham = 0, spam = 1
encoder = LabelEncoder()
df['target'] = encoder.fit_transform(df['target'])

stopwords_set = set(nltk.corpus.stopwords.words("english"))

# ========== Text Cleaning ==========
def clean_text(message):
    punctuation_set = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")  # Manually defined punctuation
    message = message.lower()  # Converts the text to lowercase
    message = ''.join(char if char not in punctuation_set else ' ' for char in message)  # Removes punctuation
    words = [word for word in message.split() if word not in stopwords_set]  # Removes stopwords and splits the message into words
    return words

df['tokens'] = df['message'].apply(clean_text)

# ========== Split ==========
X_train, X_test, y_train, y_test = train_test_split(df['tokens'], df['target'], test_size=0.2,random_state=42)

# ========== Train Naive Bayes ==========
word_counts = {0: {}, 1: {}}  # Replaced Counter with dictionaries
doc_counts = {0: 0, 1: 0}
total_words = {0: 0, 1: 0}

for tokens, label in zip(X_train, y_train):
    doc_counts[label] += 1
    for word in tokens:
        if word in word_counts[label]:
            word_counts[label][word] += 1
        else:
            word_counts[label][word] = 1
        total_words[label] += 1

vocab = set(word_counts[0].keys()).union(set(word_counts[1].keys()))
vocab_size = len(vocab)
total_docs = len(X_train)

# ========== Prediction Function ==========
def predict(tokens):
    scores = {}
    for label in [0, 1]:
        # Using basic arithmetic to calculate probabilities
        score = doc_counts[label] / total_docs
        for word in tokens:
            word_freq = word_counts[label].get(word, 0)
            word_prob = (word_freq + 1) / (total_words[label] + vocab_size)  # Laplace smoothing
            score *= word_prob  # Multiply probabilities (no logarithms used)
        scores[label] = score
    return max(scores, key=scores.get)

# ========== Evaluate ==========
predictions = []
for tokens in X_test:
    predictions.append(predict(tokens))

correct = sum(p == t for p, t in zip(predictions, y_test))
accuracy = correct / len(y_test) * 100
print(f"🔍 Manual Naive Bayes Accuracy: {accuracy:.2f}%")

# ========== Confusion Matrix Visualization ==========
cf_matrix = confusion_matrix(y_test, predictions)
plt.figure(figsize=(6, 4))
sns.heatmap(cf_matrix, annot=True, fmt="d", cmap="Blues", xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"])
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ========== Export Predictions to CSV ==========
results_df = pd.DataFrame({
    'actual': y_test,
    'predicted': predictions
})
results_df['actual'] = results_df['actual'].map({0: 'ham', 1: 'spam'})
results_df['predicted'] = results_df['predicted'].map({0: 'ham', 1: 'spam'})
results_df.to_csv('predictions.csv', index=False)
print("✅ Predictions exported to 'predictions.csv'")

# ========== Predict Custom Message ==========
input_message = input("\nEnter a message to classify: ")
input_tokens = clean_text(input_message)
prediction = predict(input_tokens)
print("Prediction:", "SPAM" if prediction == 1 else "NOT SPAM")

# ========== Spam vs Ham Word Frequency Plot ==========
spam_word_freq = word_counts[1]
ham_word_freq = word_counts[0]
top_n = 10
spam_most_common = sorted(spam_word_freq.items(), key=lambda x: x[1], reverse=True)[:top_n]
ham_most_common = sorted(ham_word_freq.items(), key=lambda x: x[1], reverse=True)[:top_n]

spam_words, spam_freqs = zip(*spam_most_common)
ham_words, ham_freqs = zip(*ham_most_common)

fig, ax = plt.subplots(figsize=(10, 6))
bar_width = 0.35
index = range(top_n)

ax.bar(index, spam_freqs, bar_width, label='Spam', color='red')
ax.bar([i + bar_width for i in index], ham_freqs, bar_width, label='Ham', color='green')

ax.set_xlabel('Words')
ax.set_ylabel('Frequency')
ax.set_title(f'Top {top_n} Words in Spam vs Ham')
ax.set_xticks([i + bar_width / 2 for i in index])
ax.set_xticklabels(spam_words, rotation=45)
ax.legend()

plt.tight_layout()
plt.show()
