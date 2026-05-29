import os
from pathlib import Path

import tweepy
import pandas as pd
import matplotlib.pyplot as plt
from textblob import TextBlob
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

BEARER_TOKEN = os.getenv("TWITTER_BEARER_TOKEN")

if not BEARER_TOKEN:
    raise ValueError("Bearer Token not found. Check your .env file.")

client = tweepy.Client(
    bearer_token=BEARER_TOKEN,
    wait_on_rate_limit=True
)


def get_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity

    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"


def get_tweets():
    file_path = BASE_DIR / "read.txt"

    if not file_path.exists():
        raise FileNotFoundError("read.txt not found in Sentiment_Analysis folder")

    text = file_path.read_text(encoding="utf-8")

    tweets = [line.strip() for line in text.splitlines() if line.strip()]

    return tweets


tweets = get_tweets()

if not tweets:
    print("No tweets found. Try changing the keyword.")
    exit()

data = []

for tweet in tweets:
    sentiment = get_sentiment(tweet)
    data.append([tweet, sentiment])

df = pd.DataFrame(data, columns=["Tweet", "Sentiment"])

print(df)

output_file = BASE_DIR / "twitter_sentiment_result.csv"
df.to_csv(output_file, index=False, encoding="utf-8")

print(f"\nResult saved at: {output_file}")

sentiment_count = df["Sentiment"].value_counts()

plt.figure(figsize=(6, 4))
sentiment_count.plot(kind="bar")
plt.title("Twitter Sentiment Analysis")
plt.xlabel("Sentiment")
plt.ylabel("Number of Tweets")
plt.tight_layout()
plt.show()