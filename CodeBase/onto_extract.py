import re
from collections import Counter
from pathlib import Path

import networkx as nx
import pandas as pd
import spacy

from rapidfuzz import fuzz
from PyPDF2 import PdfReader

PDF_PATH = "../Data/SOP-HR Onboarding.pdf"

SIMILARITY_THRESHOLD = 88

OUTPUT_SUMMARY = "summary.txt"

# ===================================================
# LOAD NLP
# ===================================================

nlp = spacy.load("en_core_web_sm")

# ===================================================
# PDF
# ===================================================

def read_pdf(path):

    reader = PdfReader(path)

    pages = []

    for page in reader.pages:

        text = page.extract_text()

        if text:
            pages.append(text)

    return "\n".join(pages)

# ===================================================
# CLEAN
# ===================================================

def clean_text(text):

    text = str(text)

    text = text.replace("\n", " ")

    text = re.sub(r"\s+", " ", text)

    return text.strip()

# ===================================================
# NODE FILTER
# ===================================================

BAD_POS = {
    "PRON",
    "DET",
    "PUNCT",
    "CCONJ",
    "SCONJ",
    "PART",
    "SYM",
    "SPACE"
}

def is_valid_node(text):

    text = clean_text(text)

    if not text:
        return False

    if len(text) < 2:
        return False

    if re.fullmatch(r"[\d\W]+", text):
        return False

    return True

# ===================================================
# NOUN PHRASES
# ===================================================

def extract_candidate_nodes(doc):

    nodes = []

    for chunk in doc.noun_chunks:

        value = clean_text(chunk.text)

        if is_valid_node(value):

            nodes.append(value)

    for ent in doc.ents:

        value = clean_text(ent.text)

        if is_valid_node(value):

            nodes.append(value)

    return nodes

# ===================================================
# ENTITY MERGING
# ===================================================

def canonicalize(nodes):

    mapping = {}

    canonicals = []

    for node in nodes:

        matched = None

        for existing in canonicals:

            score = fuzz.token_sort_ratio(
                node.lower(),
                existing.lower()
            )

            if score >= SIMILARITY_THRESHOLD:

                matched = existing
                break

        if matched:

            mapping[node] = matched

        else:

            mapping[node] = node

            canonicals.append(node)

    return mapping

# ===================================================
# RELATION EXTRACTION
# ===================================================

def get_phrase(token):

    subtree = list(token.subtree)

    subtree = sorted(
        subtree,
        key=lambda x: x.i
    )

    text = " ".join(
        t.text for t in subtree
    )

    return clean_text(text)

# ===================================================
# SVO EXTRACTION
# ===================================================

def extract_relationships(doc):

    triples = []

    for token in doc:

        if token.pos_ != "VERB":
            continue

        subjects = []

        objects = []

        for child in token.children:

            if child.dep_ in (
                "nsubj",
                "nsubjpass"
            ):

                subjects.append(
                    get_phrase(child)
                )

            elif child.dep_ in (
                "dobj",
                "obj",
                "pobj",
                "attr"
            ):

                objects.append(
                    get_phrase(child)
                )

        for s in subjects:

            for o in objects:

                if (
                    is_valid_node(s)
                    and is_valid_node(o)
                ):

                    triples.append(

                        (
                            s,
                            token.lemma_.upper(),
                            o
                        )

                    )

    return triples

# ===================================================
# BUILD GRAPH
# ===================================================

def build_graph(text):

    doc = nlp(text)

    raw_nodes = extract_candidate_nodes(
        doc
    )

    mapping = canonicalize(raw_nodes)

    G = nx.MultiDiGraph()

    mention_counter = Counter()

    # ---------------------------------------
    # create nodes
    # ---------------------------------------

    for node in raw_nodes:

        canonical = mapping[node]

        mention_counter[canonical] += 1

        if not G.has_node(canonical):

            G.add_node(

                canonical,

                label="Concept"

            )

    # ---------------------------------------
    # relationships
    # ---------------------------------------

    triples = extract_relationships(doc)

    for s, r, o in triples:

        s = mapping.get(s, s)

        o = mapping.get(o, o)

        if not G.has_node(s):
            G.add_node(s)

        if not G.has_node(o):
            G.add_node(o)

        G.add_edge(

            s,

            o,

            relation=r

        )

    # ---------------------------------------
    # node properties
    # ---------------------------------------

    for node in G.nodes:

        G.nodes[node][
            "mentions"
        ] = mention_counter[node]

    return G

# ===================================================
# EXPORT NEO4J
# ===================================================

def export_neo4j(G):

    nodes = []

    for node, attrs in G.nodes(
        data=True
    ):

        nodes.append({

            "id": node,

            "label": attrs.get(
                "label",
                "Concept"
            ),

            "mentions": attrs.get(
                "mentions",
                0
            )
        })

    edges = []

    for u, v, attrs in G.edges(
        data=True
    ):

        edges.append({

            "source": u,

            "target": v,

            "relation": attrs.get(
                "relation",
                "RELATED_TO"
            )
        })

    pd.DataFrame(
        nodes
    ).to_csv(
        "neo4j_nodes.csv",
        index=False
    )

    pd.DataFrame(
        edges
    ).to_csv(
        "neo4j_edges.csv",
        index=False
    )

# ===================================================
# SUMMARY
# ===================================================

def write_summary(G):

    with open(
        OUTPUT_SUMMARY,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "GRAPH SUMMARY\n"
        )

        f.write(
            "=" * 80 + "\n\n"
        )

        f.write(
            f"Total Nodes : {G.number_of_nodes()}\n"
        )

        f.write(
            f"Total Relationships : {G.number_of_edges()}\n\n"
        )

        # -------------------------------
        # NODES
        # -------------------------------

        f.write(
            "NODES\n"
        )

        f.write(
            "-" * 80 + "\n\n"
        )

        for node, attrs in sorted(
            G.nodes(data=True)
        ):

            f.write(
                f"{node}\n"
            )

            for k, v in attrs.items():

                f.write(
                    f"    {k}: {v}\n"
                )

            f.write("\n")

        # -------------------------------
        # RELATIONSHIPS
        # -------------------------------

        f.write(
            "\nRELATIONSHIPS\n"
        )

        f.write(
            "-" * 80 + "\n\n"
        )

        for u, v, attrs in G.edges(
            data=True
        ):

            f.write(

                f"{u} "
                f"--[{attrs['relation']}]--> "
                f"{v}\n"

            )

# ===================================================
# MAIN
# ===================================================

def main():

    text = read_pdf(
        PDF_PATH
    )

    G = build_graph(
        text
    )

    export_neo4j(G)

    write_summary(G)

    nx.write_graphml(
        G,
        "knowledge_graph.graphml"
    )

    print(
        f"Nodes: {G.number_of_nodes()}"
    )

    print(
        f"Relationships: {G.number_of_edges()}"
    )

    print(
        "summary.txt created"
    )

    print(
        "neo4j_nodes.csv created"
    )

    print(
        "neo4j_edges.csv created"
    )

if __name__ == "__main__":
    main()
