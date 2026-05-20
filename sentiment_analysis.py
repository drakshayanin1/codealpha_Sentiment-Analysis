import pandas as pd
from textblob import TextBlob
import matplotlib.pyplot as plt

# -----------------------------
# 1. LOAD DATASET
# -----------------------------
df = pd.read_csv("quotes.csv")

print("First 5 rows:")
print(df.head())

# -----------------------------
# 2. CLEAN TEXT COLUMN
# -----------------------------
df["Quotes"] = df["Quotes"].astype(str)

# -----------------------------
# 3. SENTIMENT FUNCTION
# -----------------------------
def get_sentiment(text):
    analysis = TextBlob(text)
    polarity = analysis.sentiment.polarity

    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"

# -----------------------------
# 4. APPLY SENTIMENT ANALYSIS
# -----------------------------
df["Sentiment"] = df["Quotes"].apply(get_sentiment)

print("\nDataset with Sentiment:")
print(df.head())

# -----------------------------
# 5. COUNT SENTIMENTS
# -----------------------------
sentiment_counts = df["Sentiment"].value_counts()

print("\nSentiment Counts:")
print(sentiment_counts)

# -----------------------------
# 6. PIE CHART VISUALIZATION
# -----------------------------
plt.figure(figsize=(6,6))
plt.pie(sentiment_counts, labels=sentiment_counts.index, autopct='%1.1f%%')
plt.title("Sentiment Distribution")
plt.show()

# -----------------------------
# 7. BAR CHART VISUALIZATION
# -----------------------------
plt.figure()
plt.bar(sentiment_counts.index, sentiment_counts.values)
plt.title("Sentiment Analysis Count")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.show()