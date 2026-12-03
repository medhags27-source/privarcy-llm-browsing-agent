import ast
from datasets import load_dataset

dataset = load_dataset(
    "nvidia/Nemotron-PII",
    split="train",
    streaming=True
)

shown = 0

for i, row in enumerate(dataset):
    if i >= 1000 or shown >= 5:
        break

    spans = ast.literal_eval(row["spans"])

    for span in spans:
        start = span.get("start")
        end = span.get("end")
        annotated = span.get("text")

        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or start < 0
            or end <= start
            or end > len(row["text"])
            or row["text"][start:end] != annotated
        ):
            print("\nRECORD:", i)
            print("LABEL:", span.get("label"))
            print("START:", start, "END:", end)
            print("ANNOTATED:", repr(annotated))
            print("ACTUAL:", repr(row["text"][start:end])
                  if isinstance(start, int) and isinstance(end, int)
                  and 0 <= start <= end <= len(row["text"])
                  else "INVALID OFFSETS")
            print("FULL TEXT:", repr(row["text"][:500]))

            shown += 1
            if shown >= 5:
                break
