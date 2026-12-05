import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from data import load_data


def topic_words(model, feature_names, n=10): #Top n words for each topic, as a table.
    rows = []
    for i, topic in enumerate(model.components_):
        words = [feature_names[j] for j in topic.argsort()[:-n - 1:-1]]
        rows.append({"topic": i, "top_words": ", ".join(words)})
    return pd.DataFrame(rows)


def fit_topics(df, text_col="processed_text", n_topics=6): # Fit LDA on a text column and give each row its main topic.
    cv = CountVectorizer(min_df=2, max_df=0.6)
    dtm = cv.fit_transform(df[text_col])
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42)
    doc_topic = lda.fit_transform(dtm)

    df = df.copy()
    df["topic"] = doc_topic.argmax(axis=1)
    words = topic_words(lda, cv.get_feature_names_out())
    return df, words, lda, cv


def leaderboard(df, words_df): # Topics ranked by how many posts fall into each.
    counts = df["topic"].value_counts().rename("posts").reset_index()
    return counts.merge(words_df, on="topic").sort_values("posts", ascending=False)


def example_posts(df, topic, n=3): # A few post titles from one topic, to show under the leaderboard.
    return df.loc[df["topic"] == topic, "title"].head(n).tolist()


if __name__ == "__main__":
    media, essays, emo_df = load_data()
    media_topics, words, lda, cv = fit_topics(media)
    board = leaderboard(media_topics, words)
    print(board)
    for t in board["topic"]:
        print(f"Topic {t}:", example_posts(media_topics, t))