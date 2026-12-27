
import math

import requests

from knowledge_retrieval import load_knowledge


EMBEDDING_MODEL = "nomic-embed-text:v1.5"

EMBEDDING_URL = "http://127.0.0.1:11434/api/embed"

EMBEDDING_DIMENSIONS = 768

BATCH_SIZE = 8

REQUEST_TIMEOUT = 180


# Generate embeddings using the local Ollama model
def generate_embeddings(texts, prefix):

    if not texts:
        return []

    if prefix not in {"search_document", "search_query"}:
        raise ValueError("Invalid embedding prefix.")

    if any(
        not isinstance(text, str) or not text.strip()
        for text in texts
    ):
        raise ValueError("Embedding input must contain text.")

    prepared_texts = [
        f"{prefix}: {text}"
        for text in texts
    ]

    payload = {
        "model": EMBEDDING_MODEL,
        "input": prepared_texts,
        "truncate": False,
        "options": {
            "num_ctx": 2048
        }
    }

    # Use only the local Ollama connection
    with requests.Session() as session:

        session.trust_env = False

        response = session.post(
            EMBEDDING_URL,
            json=payload,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=False
        )

        response.raise_for_status()

        result = response.json()

    embeddings = result.get("embeddings")

    if not isinstance(embeddings, list):
        raise ValueError(
            "Ollama did not return valid embeddings."
        )

    if len(embeddings) != len(texts):
        raise ValueError(
            "Embedding count does not match input count."
        )

    normalized_embeddings = []

    for embedding in embeddings:

        if not isinstance(embedding, list):
            raise ValueError("Invalid embedding format.")

        if len(embedding) != EMBEDDING_DIMENSIONS:
            raise ValueError(
                "Unexpected embedding dimensions."
            )

        normalized_embeddings.append(
            normalize_vector(embedding)
        )

    return normalized_embeddings


# Convert vectors into unit-length vectors
def normalize_vector(vector):

    if any(
        type(value) not in (int, float)
        or not math.isfinite(value)
        for value in vector
    ):
        raise ValueError(
            "Embedding contains invalid numerical values."
        )

    magnitude = math.sqrt(
        math.fsum(value * value for value in vector)
    )

    if magnitude == 0:
        raise ValueError("Cannot normalize a zero vector.")

    return [
        value / magnitude
        for value in vector
    ]


# Calculate cosine similarity between normalized vectors
def cosine_similarity(vector_a, vector_b):

    if len(vector_a) != len(vector_b):
        raise ValueError("Vector dimensions do not match.")

    similarity = math.fsum(
        a * b
        for a, b in zip(vector_a, vector_b)
    )

    return max(-1.0, min(1.0, similarity))


# Build an in-memory semantic index
def build_semantic_index(passages=None, report=False):

    if passages is None:
        passages = load_knowledge(report=report)

    if not passages:
        raise ValueError("No knowledge passages available.")

    semantic_index = []

    total = len(passages)

    if report:

        print(
            f"\nGenerating embeddings for "
            f"{total} knowledge passages..."
        )

    for start in range(0, total, BATCH_SIZE):

        batch = passages[start:start + BATCH_SIZE]

        texts = [
            passage["text"]
            for passage in batch
        ]

        embeddings = generate_embeddings(
            texts,
            prefix="search_document"
        )

        for passage, embedding in zip(
            batch,
            embeddings
        ):

            semantic_index.append({
                "passage": passage,
                "embedding": embedding
            })

        if report:

            print(
                f"Indexed {len(semantic_index)} "
                f"of {total} passages."
            )

    return semantic_index


# Retrieve passages based on semantic similarity
def retrieve_semantic(question, limit=3, index=None):

    if type(limit) is not int or not 1 <= limit <= 5:
        raise ValueError(
            "Limit must be between 1 and 5."
        )

    if not isinstance(question, str):
        raise ValueError("Question must be text.")

    question = question.strip()

    if not question:
        return []

    if index is None:
        index = build_semantic_index()

    query_embedding = generate_embeddings(
        [question],
        prefix="search_query"
    )[0]

    ranked_results = []

    for item in index:

        passage = item["passage"]

        score = cosine_similarity(
            query_embedding,
            item["embedding"]
        )

        ranked_results.append({
            "source": passage["source"],
            "location": passage["location"],
            "title": passage["title"],
            "text": passage["text"],
            "score": score
        })

    ranked_results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return ranked_results[:limit]


# Standalone semantic retrieval interface
def main():

    print("=" * 50)
    print("OLIST SEMANTIC RETRIEVAL ENGINE")
    print("Version 0.1 - Local Embedding Search")
    print("=" * 50)

    print(f"Embedding model: {EMBEDDING_MODEL}")
    print(f"Vector dimensions: {EMBEDDING_DIMENSIONS}")
    print("Storage: In-memory semantic index")

    try:

        index = build_semantic_index(report=True)

    except (requests.RequestException, ValueError, RuntimeError) as error:

        print(f"\nInitialization error: {error}")
        return

    print("\nSemantic index ready.")

    print(f"Knowledge passages indexed: {len(index)}")

    print("Type 'exit' to close.\n")

    while True:

        question = input("Enter your question: ").strip()

        if question.lower() == "exit":

            print("Goodbye!")
            break

        if not question:
            continue

        print("\nSearching by semantic similarity...")

        try:

            results = retrieve_semantic(
                question,
                limit=3,
                index=index
            )

        except (requests.RequestException, ValueError) as error:

            print(f"\nRetrieval error: {error}\n")
            continue

        if not results:

            print("\nNo passages available.\n")
            continue

        for number, result in enumerate(
            results,
            start=1
        ):

            print(f"\n--- RESULT {number} ---")

            print(f"Source: {result['source']}")

            print(f"Location: {result['location']}")

            print(
                f"Cosine similarity: "
                f"{result['score']:.4f}"
            )

            print(f"\n{result['text']}")

        print(
            "\nNote: Similarity ranking does not "
            "guarantee sufficient factual evidence.\n"
        )


if __name__ == "__main__":

    main()
