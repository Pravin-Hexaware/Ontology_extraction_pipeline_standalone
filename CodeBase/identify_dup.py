from pathlib import Path
from itertools import combinations

from rapidfuzz import fuzz

# ======================================================
# CONFIG
# ======================================================

INPUT_FOLDER = "../Data"

SIMILARITY_THRESHOLD = 95

# ======================================================
# LOAD FILES
# ======================================================

def load_documents():

    documents = {}

    files = list(
        Path(INPUT_FOLDER).glob("*.txt")
    )

    print(
        f"\nFound {len(files)} text files\n"
    )

    for file in files:

        try:

            with open(
                file,
                "r",
                encoding="utf-8",
                errors="ignore"
            ) as f:

                documents[file.name] = f.read()

        except Exception as ex:

            print(
                f"Failed to load {file.name}"
            )

            print(ex)

    return documents

# ======================================================
# MAIN
# ======================================================

def main():

    docs = load_documents()

    files = list(docs.keys())

    print("=" * 80)
    print("DOCUMENT SIMILARITY ANALYSIS")
    print("=" * 80)

    matches_found = False

    for file1, file2 in combinations(
        files,
        2
    ):

        score = fuzz.ratio(
            docs[file1],
            docs[file2]
        )

        if score >= SIMILARITY_THRESHOLD:

            matches_found = True

            print("\nPotential Duplicate Found")
            print("-" * 40)

            print(f"File 1 : {file1}")
            print(f"File 2 : {file2}")

            print(
                f"Similarity : {score:.2f}%"
            )

    if not matches_found:

        print(
            "\nNo duplicate documents found."
        )

    print("\n" + "=" * 80)

# ======================================================
# ENTRY
# ======================================================

if __name__ == "__main__":
    main()
