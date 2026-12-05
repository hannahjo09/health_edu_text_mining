# dependencies
from data import load_data
from Topic_Model import fit_topics, leaderboard
from Classification import train_classifier, add_emotions, topic_emotions

media, essays, emo_df = load_data()

# 1. topics
media_topics, words, lda, cv = fit_topics(media)
board = leaderboard(media_topics, words)

# 2. emotions
model, vectorizer = train_classifier(emo_df)
media_topics = add_emotions(media_topics, model, vectorizer)
board = board.merge(topic_emotions(media_topics), on="topic")

print(board)
# TODO: Gemini topic labels, crossover with essays, summaries, RAG