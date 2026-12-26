"""Local document retrieval over the .txt files in docs/.

Keyword matching is the default and needs nothing extra. Embedding search is opt-in
(RETRIEVAL_MODE=embedding) because it pulls in a large package and a model download.
Both return an empty list when nothing is relevant: no context is better than a
document about something else.
"""
import math
import re
from collections import Counter
from functools import lru_cache

from config import DOCS_DIR, RETRIEVAL_MODE
from documents import split_passages

EMBEDDING_MODEL = "all-MiniLM-L6-v2"
MIN_SIMILARITY = 0.35

STOPWORDS = set(
    "about and answer are between can compare define describe difference does example explain for from "
    "give has have how into its mean means one paragraph please sentence short simple tell terms that "
    "the their them then there these they this use used using was were what when where which who why "
    "will with work works would you your".split()
)


def load_documents(docs_dir=DOCS_DIR):
    if not docs_dir.is_dir():
        return []
    documents = []
    for path in sorted(docs_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8-sig", errors="replace").strip()
        if text:
            documents.append({"source": path.name, "text": text})
    return documents


def _keywords(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    # Dropping a plural "s" lets "tokens" match "token" ("class" is left alone).
    stems = (w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words)
    return {w for w in stems if len(w) > 2 and w not in STOPWORDS}


def _keyword_search(query, documents):
    wanted = _keywords(query)
    ranked = []
    for document in documents:
        title = _keywords(document["source"].removesuffix(".txt").replace("_", " "))
        matched = wanted & (_keywords(document["text"]) | title)
        names_topic = bool(title) and title <= wanted
        # One shared word is not enough for a longer question: "Is time travel
        # possible?" must not match a document that mentions "time complexity".
        if names_topic or len(matched) >= 2 or (matched and len(wanted) == 1):
            ranked.append((len(matched) + (2 if names_topic else 0), document))
    ranked.sort(key=lambda item: item[0], reverse=True)
    return [{**document, "score": score, "method": "keyword"} for score, document in ranked]


@lru_cache(maxsize=1)
def _embedding_model():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError(
            "RETRIEVAL_MODE=embedding needs: pip install -r requirements-embeddings.txt"
        ) from error
    return SentenceTransformer(EMBEDDING_MODEL)


def _embedding_search(query, documents, minimum=MIN_SIMILARITY):
    vectors = _embedding_model().encode(
        [query] + [document["text"] for document in documents], normalize_embeddings=True
    )
    # Vectors are normalized, so the dot product is the cosine similarity.
    similarities = [float(sum(a * b for a, b in zip(vectors[0], vector))) for vector in vectors[1:]]
    ranked = sorted(zip(similarities, documents), key=lambda item: item[0], reverse=True)
    return [
        {**document, "score": round(score, 3), "method": "embedding"}
        for score, document in ranked
        if score >= minimum
    ]


def retrieve(query, k=1, mode=RETRIEVAL_MODE, docs_dir=DOCS_DIR):
    """Return up to k relevant documents as {source, text, score, method}."""
    documents = load_documents(docs_dir)
    if not documents:
        return []
    search = _embedding_search if mode == "embedding" else _keyword_search
    return search(query, documents)[:k]


def retrieve_from_document(query, document, k=4, mode=RETRIEVAL_MODE):
    """Return the k most relevant passages of an attached document, in reading order.

    The user chose this file, so something is always returned: when no passage matches
    (for example "Summarize this"), the beginning of the document is used.
    """
    passages = [
        {"source": document["name"], "text": text, "position": position}
        for position, text in enumerate(split_passages(document["text"]))
    ]
    if len(passages) <= k:
        return [{**passage, "score": None, "method": "full document"} for passage in passages]

    if mode == "embedding":
        found = _embedding_search(query, passages, minimum=0.15)
    else:
        wanted = _keywords(query)
        words = [_keywords(passage["text"]) & wanted for passage in passages]
        frequency = Counter(word for matched in words for word in matched)
        # Words that occur in few passages say more about where the answer is.
        scores = [sum(math.log(1 + len(passages) / frequency[word]) for word in matched) for matched in words]
        found = [
            {**passage, "score": round(score, 2), "method": "keyword"}
            for score, passage in sorted(zip(scores, passages), key=lambda item: item[0], reverse=True)
            if score > 0
        ]
    if not found:
        found = [{**passage, "score": None, "method": "beginning of document"} for passage in passages]
    return sorted(found[:k], key=lambda passage: passage["position"])
