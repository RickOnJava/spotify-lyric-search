import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# Load Dataset
# -----------------------------
DATA_PATH = "data/Spotify_Million_Song_Dataset_exported.csv"
df = pd.read_csv(DATA_PATH)[["song", "artist", "text"]].dropna()

# -----------------------------
# Cleaning (LYRIC SAFE)
# -----------------------------
def clean_text(text):
    text = text.lower()
    text = text.replace("\n", " ")
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

df["clean_lyrics"] = df["text"].apply(clean_text)

# -----------------------------
# TF-IDF Vectorizer (FAST)
# -----------------------------
vectorizer = TfidfVectorizer(
    analyzer="char_wb",
    ngram_range=(4, 6),
    min_df=2
)
X = vectorizer.fit_transform(df["clean_lyrics"])

# -----------------------------
# HYBRID SEARCH (KEY FIX)
# -----------------------------
def predict(snippet, top_k=5):
    snippet_clean = clean_text(snippet)

    results = []

    # ---- 1️⃣ Exact Match Candidates ----
    exact_matches = df[df["clean_lyrics"].str.contains(snippet_clean, regex=False)]

    for _, row in exact_matches.iterrows():
        match_ratio = len(snippet_clean) / len(row["clean_lyrics"])
        results.append({
            "song": row["song"],
            "artist": row["artist"],
            "score": round(0.9 + match_ratio, 4),  # BOOST exact matches
            "method": "Exact Match"
        })

    # ---- 2️⃣ TF-IDF Ranking ----
    vec = vectorizer.transform([snippet_clean])
    sims = cosine_similarity(vec, X).flatten()

    tfidf_ranked = sims.argsort()[::-1]

    for idx in tfidf_ranked:
        if len(results) >= top_k:
            break

        song = df.iloc[idx]["song"]

        # Avoid duplicates
        if any(r["song"] == song for r in results):
            continue

        results.append({
            "song": df.iloc[idx]["song"],
            "artist": df.iloc[idx]["artist"],
            "score": round(float(sims[idx]), 4),
            "method": "TF-IDF"
        })

    # ---- Final Sort ----
    results = sorted(results, key=lambda x: x["score"], reverse=True)

    return results[:top_k]

# ---------------------------
#Accuracy Demonstration
# ---------------------------

def evaluate_top_k_accuracy(samples=30, k=5):
    correct = 0

    for i in range(samples):
        snippet = clean_text(df.iloc[i]["text"][:120])
        predictions = predict(snippet, k)
        predicted_titles = [p["song"] for p in predictions]

        if df.iloc[i]["song"] in predicted_titles:
            correct += 1

    return correct / samples


# -----------------------------
# CLI
# -----------------------------
if __name__ == "__main__":
    print("\n🎵 Spotify Lyric Search (Hybrid ML Model) 🎵\n")

    query = input("Enter a lyric snippet: ")
    results = predict(query)

    print("\n🔍 Top Predictions:\n")
    for i, r in enumerate(results, 1):
        print(f"{i}. {r['song']} — {r['artist']} "
              f"(Score: {r['score']}, Method: {r['method']})")

    run_eval = input("\nRun model accuracy evaluation? (y/n): ").lower()

    if run_eval == "y":
        print("\n📊 Model Performance:")
        print("Top-5 Accuracy:", round(evaluate_top_k_accuracy(samples=30), 2))
