import pandas as pd
from textblob import TextBlob
import matplotlib.pyplot as plt

# Read dataset
df = pd.read_csv("reviews.csv")

# Function to classify sentiment
def get_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity

    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"

# Apply function
df["Sentiment"] = df["Review"].apply(get_sentiment)

# Print result
print(df)

# Count sentiments
counts = df["Sentiment"].value_counts()

print("\nSentiment Count")
print(counts)

# Plot graph
plt.figure(figsize=(6,5))
counts.plot(kind="bar")
plt.title("Sentiment Analysis")
plt.xlabel("Sentiment")
plt.ylabel("Count")

plt.savefig("output_images/sentiment_chart.png")
plt.show()