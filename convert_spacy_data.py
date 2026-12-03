import json
from pathlib import Path
import spacy
from spacy.tokens import DocBin

INPUT = Path("data/processed")
OUTPUT = Path("data/processed/spacy")
OUTPUT.mkdir(parents=True, exist_ok=True)

nlp = spacy.blank("en")

for split in ["train", "validation", "test"]:
    input_file = INPUT / f"{split}.jsonl"
    output_file = OUTPUT / f"{split}.spacy"

    doc_bin = DocBin()
    skipped = 0

    with input_file.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            doc = nlp.make_doc(record["text"])

            entities = []
            valid = True

            for entity in record["entities"]:
                span = doc.char_span(
                    entity["start"],
                    entity["end"],
                    label=entity["label"],
                    alignment_mode="strict"
                )

                if span is None:
                    valid = False
                    break

                entities.append(span)

            if not valid:
                skipped += 1
                continue

            doc.ents = entities
            doc_bin.add(doc)

    doc_bin.to_disk(output_file)

    print(f"\n{split.upper()} CONVERTED")
    print("Saved:", output_file)
    print("Skipped due to token alignment:", skipped)

print("\nSPACY DATA CONVERSION COMPLETE!")
