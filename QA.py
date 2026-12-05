import os
import re
import json
import requests
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
from google import genai

load_dotenv()   # load GEMINI_API_KEY from .env
embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
API_KEY = os.getenv("GEMINI_API_KEY")     # never hard-code the key
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MAX_CHARS = 50_000


# ---------- 1. context input -> chunks + vectors ----------
def build_index(policy_text, chunk_size=800):
    """Split the pasted policy into chunks and embed them (kept in memory)."""
    policy_text = policy_text[:MAX_CHARS]
    paras = [p.strip() for p in re.split(r"\n\s*\n", policy_text) if p.strip()]

    chunks, current = [], ""
    for p in paras:   # merge short paragraphs so chunks aren't tiny
        if len(current) + len(p) < chunk_size:
            current += " " + p
        else:
            if current:
                chunks.append(current.strip())
            current = p
    if current:
        chunks.append(current.strip())

    return {"chunks": chunks, "vectors": embedder.encode(chunks)}


# ---------- 2. query input -> top chunks ----------
def retrieve(index, question, k=3):
    """Return the k chunks most similar to the question."""
    q_vec = embedder.encode([question])
    sims = cosine_similarity(q_vec, index["vectors"])[0]
    best = sims.argsort()[::-1][:k]
    return [index["chunks"][i] for i in best]


# ---------- 3. generate a grounded answer ----------
def ask_gemini(prompt):
    response = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
    return response.text


def answer_question(index, question, k=3):
    """Full RAG: retrieve chunks, then answer only from them."""
    sources = retrieve(index, question, k)
    context = "\n\n".join(f"[Section {i+1}] {c}" for i, c in enumerate(sources))
    prompt = f"""You help health educators understand their state's education policy.
Answer the question using ONLY the policy sections below.
Cite the section numbers you used. If the sections do not answer the question,
say "The pasted policy does not address this." Do not use outside knowledge.

{context}

Question: {question}"""
    return {"answer": ask_gemini(prompt), "sources": sources}


if __name__ == "__main__":
    policy = open("utah_policy.txt").read()      # paste Utah 53G-10-402 into this file
    index = build_index(policy)                  # input 1: context
    while True:
        q = input("\nQuestion (blank to quit): ")   # input 2: query
        if not q:
            break
        result = answer_question(index, q)
        print("\n", result["answer"])
        print("\nSources:", *result["sources"], sep="\n- ")