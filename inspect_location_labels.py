
from collections import Counter
import spacy
from spacy.tokens import DocBin

TRAIN_FILE = "data/processed/spacy/train.spacy"

nlp = spacy.blank("en")
doc_bin = DocBin().from_disk(TRAIN_FILE)
docs = list(doc_bin.get_docs(nlp.vocab))

country_counts = Counter()
state_counts = Counter()

for doc in docs:
    for ent in doc.ents:
        if ent.label_ == "country":
            country_counts[ent.text.strip()] += 1

        elif ent.label_ == "state":
            state_counts[ent.text.strip()] += 1

print("\nCOUNTRY FREQUENCIES")
print("=" * 40)

for name, count in country_counts.most_common(30):
    print(f"{name}: {count}")

print("\nUNIQUE COUNTRIES:", len(country_counts))

print("\nSTATE FREQUENCIES")
print("=" * 40)

for name, count in state_counts.most_common(20):
    print(f"{name}: {count}")

print("\nUNIQUE STATES:", len(state_counts))
