from pathlib import Path
import fitz
from docx import Document

import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ======================================================
# CONFIG
# ======================================================

REFERENCE_FOLDER = "../Data"
INPUT_DOCUMENT = "../Data/input.txt"

MODEL_NAME = "sentence-transformers/all-mpnet-base-v2"

CHUNK_SIZE = 300
TOP_K = 5

# ======================================================
# LOAD MODEL
# ======================================================

print("Loading embedding model...")

model = SentenceTransformer(MODEL_NAME)

# ======================================================
# FILE READERS
# ======================================================

def read_pdf(path):

    doc = fitz.open(path)

    text = []

    for page in doc:
        text.append(page.get_text())

    return "\n".join(text)


def read_docx(path):

    doc = Document(path)

    text = []

    for para in doc.paragraphs:

        if para.text.strip():
            text.append(para.text)

    return "\n".join(text)


def extract_text(path):

    suffix = Path(path).suffix.lower()

    try:

        if suffix == ".pdf":
            return read_pdf(path)

        elif suffix == ".docx":
            return read_docx(path)

        elif suffix == ".txt":

            with open(
                    path,
                    "r",
                    encoding="utf-8",
                    errors="ignore"
            ) as f:

                return f.read()

    except Exception as ex:

        print(ex)

    return ""

# ======================================================
# CATEGORY DETECTION
# ======================================================

def get_document_type(filename):

    filename = filename.lower()

    if "brd" in filename:
        return "BRD"

    elif "srs" in filename:
        return "SRS"

    elif "tech" in filename:
        return "Technical Specification"

    return None

# ======================================================
# CHUNKING
# ======================================================

def chunk_text(text):

    words = text.split()

    chunks = []

    for i in range(
            0,
            len(words),
            CHUNK_SIZE
    ):

        chunk = " ".join(
            words[i:i + CHUNK_SIZE]
        )

        if chunk.strip():
            chunks.append(chunk)

    return chunks

# ======================================================
# EMBEDDING
# ======================================================

def get_chunk_embeddings(text):

    chunks = chunk_text(text)

    if not chunks:
        return None

    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings

# ======================================================
# BUILD CATEGORY PROFILES
# ======================================================

def build_reference_profiles(folder_path):

    category_vectors = {}

    files = list(
        Path(folder_path).glob("*")
    )

    print(
        f"\nFound {len(files)} files\n"
    )

    for file in files:

        category = get_document_type(
            file.name
        )

        if category is None:
            continue

        print(
            f"Processing {file.name}"
        )

        text = extract_text(
            str(file)
        )

        if not text.strip():
            continue

        embeddings = get_chunk_embeddings(
            text
        )

        if embeddings is None:
            continue

        if category not in category_vectors:

            category_vectors[
                category
            ] = []

        category_vectors[
            category
        ].append(
            embeddings
        )

    category_profiles = {}

    for category, doc_embeddings in (
            category_vectors.items()
    ):

        all_chunks = np.vstack(
            doc_embeddings
        )

        category_profiles[
            category
        ] = all_chunks

        print(
            f"{category} -> "
            f"{len(all_chunks)} chunks"
        )

    return category_profiles

# ======================================================
# CLASSIFICATION
# ======================================================

def classify_document(
        input_document,
        category_profiles
):

    text = extract_text(
        input_document
    )

    if not text.strip():

        raise Exception(
            "Unable to read input document"
        )

    query_embeddings = (
        get_chunk_embeddings(text)
    )

    results = {}

    for category, profile_chunks in (
            category_profiles.items()
    ):

        similarities = []

        for q_emb in query_embeddings:

            scores = cosine_similarity(
                [q_emb],
                profile_chunks
            )[0]

            best_matches = np.sort(
                scores
            )[-TOP_K:]

            similarities.extend(
                best_matches
            )

        final_score = float(
            np.mean(similarities)
        )

        results[
            category
        ] = final_score

    predicted_category = max(
        results,
        key=results.get
    )

    return (
        predicted_category,
        results
    )

# ======================================================
# MAIN
# ======================================================

def main():

    print(
        "\nBuilding reference profiles..."
    )

    category_profiles = (
        build_reference_profiles(
            REFERENCE_FOLDER
        )
    )

    print(
        "\nClassifying document..."
    )

    prediction, results = (
        classify_document(
            INPUT_DOCUMENT,
            category_profiles
        )
    )

    print(
        "\n-------------------------"
    )

    print("CATEGORY SCORES")

    print(
        "-------------------------"
    )

    for category, score in sorted(
            results.items(),
            key=lambda x: x[1],
            reverse=True
    ):

        print(
            f"{category:<30}"
            f"{score*100:.2f}%"
        )

    print(
        "\n-------------------------"
    )

    print("FINAL RESULT")

    print(
        "-------------------------"
    )

    print(
        f"\nPrediction : {prediction}"
    )

    print(
        f"Score      : "
        f"{results[prediction]*100:.2f}%"
    )


if __name__ == "__main__":
    main()