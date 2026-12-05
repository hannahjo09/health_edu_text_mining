import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report
from data import load_data

def train_classifier(df, text_col="clean_text", label_col="label", compare=False):
    """Train an emotion classifier. Returns the fitted model and vectorizer."""
    X_train, X_test, y_train, y_test = train_test_split(
        df[text_col], df[label_col],
        test_size=0.2, random_state=42, stratify=df[label_col])

    vectorizer = TfidfVectorizer(min_df=2, max_df=0.8, ngram_range=(1, 2),
                                 token_pattern=r"[^\s]+")
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    }
    if compare:   # cross-validation is slow, so only when you ask for it
        for name, m in models.items():
            print(name, cross_val_score(m, X_train_vec, y_train, cv=5).mean())

    model = models["Logistic Regression"]
    model.fit(X_train_vec, y_train)
    print(classification_report(y_test, model.predict(X_test_vec)))
    return model, vectorizer


def add_emotions(df, model, vectorizer, text_col="clean_text"):
    """Predict an emotion for every row of a new DataFrame."""
    df = df.copy()
    df["emotion"] = model.predict(vectorizer.transform(df[text_col]))
    return df


def topic_emotions(df):
    """Most common emotion in each topic, to join to the leaderboard."""
    return (df.groupby("topic")["emotion"]
              .agg(lambda s: s.value_counts().index[0])
              .rename("main_emotion").reset_index())


if __name__ == "__main__":
    media, essays, emo_df = load_data()
    model, vectorizer = train_classifier(emo_df, compare=True)
    media_emo = add_emotions(media, model, vectorizer)
    print(media_emo["emotion"].value_counts())