import csv
import io
import math
import re
from pathlib import Path


REFERENCE_PATH = (
    Path.home()
    / "AI Portfolio"
    / "02_Datasets"
    / "Olist_BI2_Reference"
)


# ==================================================
# SAFE DOCUMENT ACCESS
# ==================================================

def read_source(filename):

    allowed_files = [
        "BI2_KPI_Dictionary.csv",
        "README_setup.txt"
    ]

    if filename not in allowed_files:
        raise ValueError("Document access not permitted.")

    path = REFERENCE_PATH / filename

    if path.resolve() != path or not path.is_file():
        raise RuntimeError("Document safety check failed.")

    try:
        return path.read_text(encoding="utf-8-sig")

    except UnicodeDecodeError:
        return path.read_text(encoding="cp1252")


# ==================================================
# KPI VALIDATION
# ==================================================

def validate_record(row):

    if None in row:
        return False

    if any(value is None for value in row.values()):
        return False

    if not row.get("Measure", "").strip():
        return False

    status = row.get("Verification status", "").strip()

    if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", status):
        return False

    return True


# ==================================================
# KPI DICTIONARY LOADING
# ==================================================

def load_kpi_dictionary(report=False):

    filename = "BI2_KPI_Dictionary.csv"
    content = read_source(filename)

    reader = csv.DictReader(
        io.StringIO(content),
        delimiter=",",
        quotechar='"',
        doublequote=True,
        skipinitialspace=False,
        strict=True
    )

    passages = []
    skipped = 0

    important_fields = [
        "Purpose / analytical question",
        "Numerator",
        "Denominator",
        "Eligible population",
        "Exclusions / missing-value treatment",
        "Limitations"
    ]

    if not reader.fieldnames or "Measure" not in reader.fieldnames:
        raise ValueError("Invalid KPI dictionary structure.")

    for row_number, row in enumerate(reader, start=1):

        if not validate_record(row):

            skipped += 1

            if report:
                print(
                    f"[DOCUMENT WARNING] "
                    f"Skipped KPI record {row_number}: "
                    f"invalid structure."
                )

            continue

        title = row.get("Measure", "")

        definition = "\n".join(
            f"{field}: {row.get(field, '')}"
            for field in important_fields
        )

        text = "\n".join(
            f"{key}: {value}"
            for key, value in row.items()
            if key and value
        )

        if text.strip():

            passages.append({
                "source": filename,
                "location": f"Data record {row_number}",
                "title": title,
                "definition": definition,
                "text": text
            })

    if report:
        print(f"Valid KPI records: {len(passages)}")
        print(f"Skipped KPI records: {skipped}")

    return passages


# ==================================================
# README LOADING
# ==================================================

def load_readme():

    filename = "README_setup.txt"
    content = read_source(filename)

    lines = content.splitlines()
    passages = []

    chunk_size = 10
    overlap = 2
    step = chunk_size - overlap

    for start in range(0, len(lines), step):

        chunk = lines[start:start + chunk_size]
        text = "\n".join(chunk).strip()

        if text:

            passages.append({
                "source": filename,
                "location": (
                    f"Lines {start + 1}-"
                    f"{start + len(chunk)}"
                ),
                "title": "",
                "definition": text,
                "text": text
            })

    return passages


def load_knowledge(report=False):

    return (
        load_kpi_dictionary(report)
        + load_readme()
    )


# ==================================================
# TEXT NORMALIZATION
# ==================================================

def token_sequence(text):

    stop_words = {
        "what", "which", "how", "why", "is", "are",
        "was", "were", "the", "a", "an", "of",
        "to", "in", "on", "and", "for", "does",
        "do", "did", "me", "tell", "explain",
        "by", "with", "from", "as"
    }

    normalization = {
        "sellers": "seller",
        "orders": "order",
        "classified": "class",
        "classification": "class",
        "classifications": "class",
        "classes": "class",
        "associations": "association",
        "links": "association",
        "link": "association",
        "deliveries": "delivery",
        "rates": "rate",
        "counts": "count"
    }

    words = re.findall(r"[a-z0-9]+", text.lower())

    return [
        normalization.get(word, word)
        for word in words
        if word not in stop_words
    ]


def tokenize(text):

    return set(token_sequence(text))


# ==================================================
# KPI TITLE PHRASE MATCHING
# ==================================================

def title_phrase_tokens(title):

    # Remove trailing currency or percentage units
    # only when matching KPI titles.
    clean_title = re.sub(
        r"\s*\([^)]*[$€£%][^)]*\)\s*$",
        "",
        title
    )

    return token_sequence(clean_title)


def contains_phrase(question_tokens, phrase_tokens):

    if len(set(phrase_tokens)) < 2:
        return False

    phrase_length = len(phrase_tokens)

    for index in range(
        len(question_tokens) - phrase_length + 1
    ):

        if (
            question_tokens[index:index + phrase_length]
            == phrase_tokens
        ):
            return True

    return False


# ==================================================
# RELEVANCE RANKING
# ==================================================

def retrieve_passages(question, limit=3, passages=None):

    if type(limit) is not int or not 1 <= limit <= 5:
        raise ValueError("Limit must be between 1 and 5.")

    if passages is None:
        passages = load_knowledge()

    question_tokens = token_sequence(question)
    question_words = set(question_tokens)

    if not question_words:
        return []

    passage_words = [
        tokenize(passage["text"])
        for passage in passages
    ]

    word_weights = {}

    for word in question_words:

        frequency = sum(
            word in item for item in passage_words
        )

        word_weights[word] = math.log(
            (len(passages) + 1) / (frequency + 1)
        ) + 1

    ranked_results = []

    for passage, words in zip(passages, passage_words):

        title_words = tokenize(passage["title"])
        definition_words = tokenize(
            passage["definition"]
        )

        body_matches = question_words.intersection(words)

        title_matches = question_words.intersection(
            title_words
        )

        definition_matches = question_words.intersection(
            definition_words
        )

        body_score = sum(
            word_weights[word]
            for word in body_matches
        )

        title_score = sum(
            word_weights[word]
            for word in title_matches
        )

        definition_score = sum(
            word_weights[word]
            for word in definition_matches
        )

        # KPI definitions receive a stronger weight.
        # README definitions repeat their passage text,
        # so they receive a lower weight.
        if passage["title"]:
            definition_weight = 2
        else:
            definition_weight = 1

        # Reward exact KPI title matches dynamically.
        phrase_tokens = title_phrase_tokens(
            passage["title"]
        )

        phrase_score = 0

        if contains_phrase(
            question_tokens,
            phrase_tokens
        ):

            phrase_score = 8 * sum(
                word_weights.get(word, 0)
                for word in set(phrase_tokens)
            )

        score = (
            body_score
            + 3 * title_score
            + definition_weight * definition_score
            + phrase_score
        )

        if score > 0:

            ranked_results.append({
                "source": passage["source"],
                "location": passage["location"],
                "title": passage["title"],
                "text": passage["text"],
                "score": round(score, 3)
            })

    ranked_results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return ranked_results[:limit]


# ==================================================
# RETRIEVAL ENGINE TEST
# ==================================================

if __name__ == "__main__":

    print("=" * 50)
    print("OLIST KNOWLEDGE RETRIEVAL ENGINE")
    print("Version 0.5 - Enhanced Relevance Ranking")
    print("=" * 50)

    knowledge = load_knowledge(report=True)

    print(f"Knowledge passages loaded: {len(knowledge)}")
    print("Type 'exit' to close.\n")

    while True:

        question = input("Enter your question: ").strip()

        if question.lower() == "exit":
            print("Goodbye!")
            break

        if not question:
            continue

        results = retrieve_passages(
            question,
            passages=knowledge
        )

        if not results:

            print("\nNo relevant passages found.\n")

        else:

            for number, result in enumerate(
                results,
                start=1
            ):

                print(f"\n--- RESULT {number} ---")
                print(f"Source: {result['source']}")
                print(f"Location: {result['location']}")
                print(f"Relevance score: {result['score']}")
                print(f"\n{result['text']}")

            print()
