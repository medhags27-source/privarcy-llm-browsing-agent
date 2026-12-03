
from collections import Counter
from pathlib import Path

import spacy
from spacy.tokens import DocBin

nlp = spacy.blank("en")

files = {
    "TRAIN": Path("data/processed/spacy/train.spacy"),
    "VALIDATION": Path("data/processed/spacy/validation.spacy"),
    "TEST": Path("data/processed/spacy/test.spacy")
}

for split_name, file_path in files.items():
    doc_bin = DocBin().from_disk(file_path)
    docs = list(doc_bin.get_docs(nlp.vocab))

    countries = Counter()
    states = Counter()

    for doc in docs:
        for ent in doc.ents:
            if ent.label_ == "country":
                countries[ent.text.strip()] += 1
            elif ent.label_ == "state":
                states[ent.text.strip()] += 1

    print(f"\n{'=' * 45}")
    print(split_name)
    print("=" * 45)

    print("\nCOUNTRIES:")
    for name, count in countries.most_common(10):
        print(f"{name}: {count}")

    print("\nSTATES:")
    for name, count in states.most_common(10):
        print(f"{name}: {count}")
