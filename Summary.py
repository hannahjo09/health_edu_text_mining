import networkx as nx
import pandas as pd
from nltk.tokenize import sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")   # from your Vector Database notebook


# ---------- 1. crossover: which essays match each topic ----------
def match_essays(media_topics, essays, top_k=3):
    """For each Reddit topic, find the most similar abstracts."""
    # one "topic document" = all post text in that topic
    topic_docs = media_topics.groupby("topic")["clean_text"].apply(" ".join)

    topic_vecs = embedder.encode(topic_docs.tolist())
    essay_vecs = embedder.encode(essays["clean_text"].tolist())
    sims = cosine_similarity(topic_vecs, essay_vecs)   # rows = topics, cols = essays

    rows = []
    for i, topic in enumerate(topic_docs.index):
        best = sims[i].argsort()[::-1][:top_k]
        rows.append({
            "topic": topic,
            "match_score": sims[i][best].mean(),    # how well research covers it
            "essay_idx": essays.index[best].tolist(),
            "essay_titles": essays["title"].iloc[best].tolist(),
        })
    return pd.DataFrame(rows).sort_values("match_score", ascending=False)


# ---------- 2. TextRank summary (from the Extraction notebook) ----------
def textrank_summarize(text, top_n=3):
    """Return the top_n most central sentences, in original order."""
    sentences = sent_tokenize(text)
    if len(sentences) <= top_n:
        return text
    vecs = TfidfVectorizer(stop_words="english").fit_transform(sentences)
    sim = cosine_similarity(vecs)
    scores = nx.pagerank(nx.from_numpy_array(sim))
    top = sorted(sorted(scores, key=scores.get, reverse=True)[:top_n])
    return " ".join(sentences[i] for i in top)


def summarize_matches(matches, essays, top_n=3):
    """Add a research summary for each topic from its matched abstracts."""
    matches = matches.copy()
    matches["research_summary"] = matches["essay_idx"].apply(
        lambda idx: textrank_summarize(" ".join(essays.loc[idx, "text"]), top_n))
    return matches


if __name__ == "__main__":
    from data import load_data
    from Topic_Model import fit_topics
    media, essays, emo_df = load_data()
    media_topics, words, lda, cv = fit_topics(media)
    matches = summarize_matches(match_essays(media_topics, essays), essays)
    print(matches[["topic", "match_score", "essay_titles"]])
    print(matches["research_summary"].iloc[0])