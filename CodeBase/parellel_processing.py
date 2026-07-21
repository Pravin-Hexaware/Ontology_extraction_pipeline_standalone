from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import threading
import time

import fitz
from docx import Document

from lingua import LanguageDetectorBuilder

# ==========================================================
# CONFIG
# ==========================================================

INPUT_FOLDER = "../Data"

MAX_CHARS = 1000
MAX_WORKERS = 16

# ==========================================================
# LANGUAGE DETECTOR
# ==========================================================

detector = (
    LanguageDetectorBuilder
    .from_all_languages()
    .build()
)

# ==========================================================
# PDF READER
# ==========================================================

def read_pdf(file_path):

    text = []

    try:

        doc = fitz.open(file_path)

        for page in doc:

            text.append(page.get_text())

            if len("".join(text)) >= MAX_CHARS:
                break

        doc.close()

    except Exception as ex:

        print(f"[ERROR] PDF: {file_path}")
        print(ex)

    return "".join(text)[:MAX_CHARS]

# ==========================================================
# DOCX READER
# ==========================================================

def read_docx(file_path):

    try:

        doc = Document(file_path)

        text = []
        current_length = 0

        for para in doc.paragraphs:

            if not para.text.strip():
                continue

            text.append(para.text)

            current_length += len(para.text)

            if current_length >= MAX_CHARS:
                break

        return "\n".join(text)[:MAX_CHARS]

    except Exception as ex:

        print(f"[ERROR] DOCX: {file_path}")
        print(ex)

    return ""

# ==========================================================
# TXT READER
# ==========================================================

def read_txt(file_path):

    try:

        with open(
            file_path,
            "r",
            encoding="utf-8",
            errors="ignore"
        ) as f:

            return f.read(MAX_CHARS)

    except Exception as ex:

        print(f"[ERROR] TXT: {file_path}")
        print(ex)

    return ""

# ==========================================================
# GENERIC FILE READER
# ==========================================================

def extract_text(file_path):

    suffix = Path(file_path).suffix.lower()

    if suffix == ".pdf":
        return read_pdf(file_path)

    elif suffix == ".docx":
        return read_docx(file_path)

    elif suffix == ".txt":
        return read_txt(file_path)

    return ""

# ==========================================================
# LANGUAGE DETECTION
# ==========================================================

def detect_language(text):

    if not text.strip():
        return "UNKNOWN"

    try:

        language = detector.detect_language_of(text)

        if language is None:
            return "UNKNOWN"

        return language.name

    except Exception:
        return "UNKNOWN"

# ==========================================================
# PROCESS SINGLE FILE
# ==========================================================

def process_file(file_path):

    thread_id = threading.get_ident()

    start_time = time.perf_counter()

    print(
        f"START | "
        f"{file_path.name} | "
        f"Thread={thread_id}"
    )

    # Simulate heavy work
    # Remove this in production
    time.sleep(5)

    text = extract_text(str(file_path))

    language = detect_language(text)

    elapsed = time.perf_counter() - start_time

    print(
        f"END   | "
        f"{file_path.name} | "
        f"Thread={thread_id} | "
        f"Time={elapsed:.2f}s"
    )

    return {
        "file": file_path.name,
        "language": language,
        "characters": len(text),
        "time_taken": elapsed,
        "thread": thread_id
    }

# ==========================================================
# MAIN
# ==========================================================

def main():

    overall_start = time.perf_counter()

    files = list(
        Path(INPUT_FOLDER).glob("*")
    )

    print(
        f"\nFound {len(files)} files\n"
    )

    results = []

    with ThreadPoolExecutor(
        max_workers=MAX_WORKERS
    ) as executor:

        futures = {

            executor.submit(
                process_file,
                file
            ): file

            for file in files
        }

        for future in as_completed(futures):

            try:

                result = future.result()

                results.append(result)

                print(
                    f"[DONE] "
                    f"{result['file']} -> "
                    f"{result['language']} | "
                    f"{result['characters']} chars | "
                    f"{result['time_taken']:.2f}s | "
                    f"Thread={result['thread']}"
                )

            except Exception as ex:

                print(
                    f"[FAILED] {ex}"
                )

    overall_elapsed = (
        time.perf_counter()
        - overall_start
    )

    print("\n")
    print("=" * 80)
    print("FINAL RESULTS")
    print("=" * 80)

    for result in sorted(
        results,
        key=lambda x: x["file"].lower()
    ):

        print(
            f"{result['file']:<35}"
            f"{result['language']:<15}"
            f"{result['characters']:<10}"
            f"{result['time_taken']:.2f}s"
        )

    print("\n")
    print("=" * 80)
    print(
        f"TOTAL EXECUTION TIME: "
        f"{overall_elapsed:.2f} seconds"
    )
    print("=" * 80)

# ==========================================================
# ENTRY POINT
# ==========================================================

if __name__ == "__main__":
    main()