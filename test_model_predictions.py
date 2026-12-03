
import spacy

nlp = spacy.load("models/pii_ner/model-best")

test_sentences = [
    "India is a country.",
    "Karnataka is a state.",
    "John Smith lives in India.",
    "Artificial intelligence helps computers process information."
]

for sentence in test_sentences:
    doc = nlp(sentence)

    print("\nText:", sentence)

    if doc.ents:
        for entity in doc.ents:
            print(
                "Detected:", entity.text,
                "| Label:", entity.label_
            )
    else:
        print("No entities detected.")
