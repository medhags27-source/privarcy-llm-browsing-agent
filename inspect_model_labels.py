
import spacy

nlp = spacy.load("models/pii_ner/model-best")

print("\nMODEL LABELS")
print("=" * 40)

for label in sorted(nlp.get_pipe("ner").labels):
    print(label)

print("\nTOTAL LABELS:", len(nlp.get_pipe("ner").labels))
