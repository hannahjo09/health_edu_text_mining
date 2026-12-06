import streamlit as st
from data import load_data
from Topic_Model import fit_topics, leaderboard, label_topics
from Classification import train_classifier, add_emotions, topic_emotions
from Summary import match_essays, summarize_matches
from QA import build_index, answer_question

st.set_page_config(page_title="Menstrual Health Educator Resource", layout="wide")
st.title("Menstrual Health Education Resource")
st.caption("What young people are asking, what research says, and how it fits your state's policy.")


# ---------- run the models once and cache them ----------
@st.cache_resource
def run_pipeline():
    media, essays, emo_df = load_data()
    media_topics, words, lda, cv = fit_topics(media)
    print(words)
    model, vectorizer = train_classifier(emo_df)
    media_topics = add_emotions(media_topics, model, vectorizer)
    board = leaderboard(media_topics, words).merge(topic_emotions(media_topics), on="topic")
    matches = summarize_matches(match_essays(media_topics, essays), essays)
    board["label"] = board["topic"].map(label_topics(media_topics, words))
    return media_topics, board, matches

with st.spinner("Loading models..."):
    media_topics, board, matches = run_pipeline()

tab1, tab2, tab3 = st.tabs(["Top topics", "Research crossover", "Ask about your policy"])

# ---------- tab 1: curiosity leaderboard ----------
with tab1:
    st.header("What people are talking about")
    display = board[["label", "main_emotion", "posts"]].rename(columns={
        "label": "Topic",
        "main_emotion": "Associated Emotion",
        "posts": "Related Posts",
    })
    st.dataframe(display, hide_index=True)
    for t, label in zip(board["topic"], board["label"]):
        with st.expander(f"Example posts: {label}"):
            posts = media_topics.loc[media_topics["topic"] == t, ["title", "text"]].head(3)
            for _, p in posts.iterrows():
                body = p["text"][:300] + ("..." if len(p["text"]) > 300 else "")
                st.markdown(f"- **{p['title']}**\n    - {body}")

# ---------- tab 2: crossover + summaries ----------
with tab2:
    st.header("Where conversation meets research")
    topic_names = dict(zip(board["topic"], board["label"]))
    for _, row in matches.iterrows():
        name = topic_names.get(row["topic"], f"Topic {row['topic']}")
        st.subheader(f"{name}  (match {row['match_score']:.2f})")
        st.write(row["research_summary"])
        st.caption("Sources: " + "; ".join(row["essay_titles"]))

# ---------- tab 3: policy RAG ----------
with tab3:
    st.header("Ask about your state's policy")
    policy = st.text_area("1. Paste your state's health education code", height=250)
    question = st.text_input("2. Ask a question")

    if st.button("Ask") and policy and question:
        if st.session_state.get("policy") != policy:   # only re-embed on a new paste
            st.session_state["index"] = build_index(policy)
            st.session_state["policy"] = policy
        with st.spinner("Thinking..."):
            result = answer_question(st.session_state["index"], question)
        st.markdown(result["answer"])
        with st.expander("Policy sections used"):
            for s in result["sources"]:
                st.write(s)