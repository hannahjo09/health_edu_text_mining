import os
import re
import html
import pandas as pd
import contractions
import spacy

CACHE = "cache"

# ---------- cleaning tools (set up once) ----------
URL_RE = re.compile(r"http\S+|www\.\S+")
WS_RE = re.compile(r"\s+")
NON_LETTER_RE = re.compile(r"[^a-z\s]")
ZWSP = chr(0x200B)   # Reddit's invisible spacer

nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

import nltk
nltk.download("stopwords", quiet=True)

STOPWORDS = set(stopwords.words("english"))

STOPWORDS = set(stopwords.words("english"))
STOPWORDS |= {"period", "periods", "like", "just", "get", "really",
              "know", "feel", "thing", "also", "would", "im",
              "day", "time", "take", "one", "menstrual", "woman",
              "try", "girl", "girls"}   # domain filler, tune as you go


def light_clean(text):
    """Light cleaning for sentiment and embeddings.
    Keeps emojis, case, punctuation and negations."""
    if pd.isna(text):
        return ""
    text = html.unescape(str(text))
    text = text.replace(ZWSP, " ")
    text = URL_RE.sub("", text)
    text = WS_RE.sub(" ", text)
    return text.strip()


def heavy_clean(text):
    """Heavy cleaning for topic modeling.
    Lowercase, no emojis or punctuation, no stopwords, lemmatized."""
    text = light_clean(text)
    text = contractions.fix(text.lower())
    text = NON_LETTER_RE.sub(" ", text)
    doc = nlp(text)
    tokens = [tok.lemma_ for tok in doc
              if tok.lemma_ not in STOPWORDS and len(tok.lemma_) > 2]
    return " ".join(tokens)


# ---------- per-dataset cleaning ----------
def clean_docs(df):
    """media and essays: combine title and text, dedupe, add both clean columns."""
    df = df.dropna(subset=["text"]).copy() if df["text"].isna().all() == False else df.copy()
    df["all_text"] = df["title"].fillna("") + " " + df["text"].fillna("")
    df = df.drop_duplicates(subset="all_text")
    df["clean_text"] = df["all_text"].apply(light_clean)
    df = df[df["clean_text"].str.len() > 0].copy()
    df["processed_text"] = df["clean_text"].apply(heavy_clean)
    return df


def clean_emo(emo):
    """GoEmotions: one row per comment, labeled with the emotion most raters chose."""
    emotions = list(emo.columns[9:])   # admiration ... neutral
    emo = emo[~emo["example_very_unclear"]]
    emo = emo.groupby("id").agg({"text": "first", **{e: "sum" for e in emotions}})
    emo["label"] = emo[emotions].idxmax(axis=1)
    emo["clean_text"] = emo["text"].apply(light_clean)
    return emo[["text", "clean_text", "label"]].reset_index()


# ---------- build and cache ----------
def build_data():
    """Load and clean all three datasets. Slow, so it runs only when needed."""
    media = pd.read_csv("media.csv")
    essays = pd.read_csv("essays.csv")
    # TODO: re-run the Semantic Scholar scraper with the time delay from Unit 1
    emo = pd.read_csv("hf://datasets/mrm8488/goemotions/goemotions.csv")

    media = clean_docs(media)
    essays = clean_docs(essays.dropna(subset=["text"]))
    emo_df = clean_emo(emo)
    return media, essays, emo_df


def load_data(rebuild=False):
    """Load cleaned data from the cache, or build it the first time."""
    os.makedirs(CACHE, exist_ok=True)
    paths = [f"{CACHE}/{n}.pkl" for n in ("media", "essays", "emo")]
    if rebuild or not all(os.path.exists(p) for p in paths):
        dfs = build_data()
        for df, p in zip(dfs, paths):
            df.to_pickle(p)
        return dfs
    return tuple(pd.read_pickle(p) for p in paths)


if __name__ == "__main__":
    media, essays, emo_df = load_data(rebuild=True)
    print("media:", media.shape)
    print("essays:", essays.shape)
    print("emo:", emo_df.shape)
    print(emo_df["label"].value_counts().head(10))
