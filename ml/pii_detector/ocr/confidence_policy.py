"""Low-confidence OCR segment policy.

Replaces "block the page if ANY segment is below the threshold" with:

  1. page-level mean-confidence gate                      (unchanged)
  2. segments below `minimum_segment` are MASKED, not fatal: their text becomes
     [UNREADABLE] and their image region is blacked out
  3. block if too many segments are uncertain             (count limit)
  4. block if too much of the text area is uncertain      (area limit)
  5. block if an uncertain segment looks sensitive        (digits or '@')  [optional]
  6. block if nothing readable remains

Everything is fail-closed: any violated limit raises ValueError, the same exception type
OCRPipeline already uses for blocks. No I/O and no OpenCV in this module so it is cheap to test.

Why masking uncertain segments is safe: a masked segment contributes neither text nor pixels
to what the LLM receives. The risk that remains is an under-sized bounding box on distorted
text, which is what the area limit and the (optional) risky-content rule guard against.
"""
from dataclasses import dataclass, field

UNREADABLE_LABEL = "UNREADABLE"
LOW_CONF_REASON = "LOW_CONF"


def _box_area(bounding_box):
    xs = [float(p[0]) for p in bounding_box]
    ys = [float(p[1]) for p in bounding_box]
    return max(0.0, max(xs) - min(xs)) * max(0.0, max(ys) - min(ys))


def looks_sensitive(text):
    """Cheap, detector-independent check: an uncertain segment with '@' or 4+ digits could be
    a mangled email, phone or card number that no PII detector will recognise."""
    return "@" in text or sum(ch.isdigit() for ch in text) >= 4


@dataclass
class PolicyDecision:
    low_indices: list = field(default_factory=list)     # segment indices to mask as UNREADABLE
    count_fraction: float = 0.0
    area_fraction: float = 0.0
    risky_indices: list = field(default_factory=list)


@dataclass
class ConfidencePolicy:
    minimum_mean: float = 0.50
    minimum_segment: float = 0.60
    max_low_count_fraction: float = 0.30
    max_low_area_fraction: float = 0.30
    block_on_risky_low_conf: bool = True
    mode: str = "mask"          # "mask" (new behaviour) or "block" (legacy: any low segment blocks)

    def __post_init__(self):
        if self.mode not in ("mask", "block"):
            raise ValueError("mode must be 'mask' or 'block'")
        for name in ("minimum_mean", "minimum_segment", "max_low_count_fraction",
                     "max_low_area_fraction"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1")

    def evaluate(self, segments, mean_confidence, covered_indices=(), population=None):
        """Return a PolicyDecision, or raise ValueError to block the page.

        covered_indices: segments that are masked anyway (for PII). They are not 'uncertain text
        that would be released', so they count toward neither the limits nor the risky check."""
        if not segments:
            raise ValueError("OCR detected no usable text")

        if mean_confidence < self.minimum_mean:
            raise ValueError("Initial OCR confidence too low")

        covered = set(covered_indices)
        population = list(population) if population is not None else segments
        low = [s for s in segments
               if s["confidence"] < self.minimum_segment and self._index(segments, s) not in covered]
        decision = PolicyDecision(low_indices=[self._index(segments, s) for s in low])
        if not low:
            return decision

        if self.mode == "block":
            raise ValueError(f"{len(low)} OCR segment(s) have low confidence. Release blocked.")

        total_area = sum(_box_area(s["bounding_box"]) for s in population) or 1.0
        decision.count_fraction = len(low) / len(population)
        decision.area_fraction = sum(_box_area(s["bounding_box"]) for s in low) / total_area

        if decision.count_fraction > self.max_low_count_fraction:
            raise ValueError(
                f"{len(low)} of {len(segments)} OCR segments have low confidence "
                f"(count limit {self.max_low_count_fraction:.0%}). Release blocked.")

        if decision.area_fraction > self.max_low_area_fraction:
            raise ValueError(
                f"Low confidence OCR segments cover {decision.area_fraction:.0%} of the text area "
                f"(area limit {self.max_low_area_fraction:.0%}). Release blocked.")

        decision.risky_indices = [self._index(segments, s) for s in low
                                  if looks_sensitive(s.get("text", ""))]
        if self.block_on_risky_low_conf and decision.risky_indices:
            raise ValueError(
                f"{len(decision.risky_indices)} low confidence segment(s) look like they contain "
                "digits or '@'. Release blocked.")

        if len(low) == len(population):
            raise ValueError("No readable OCR content remains after masking low-confidence segments")

        return decision

    @staticmethod
    def _index(segments, segment):
        return segment.get("index", segments.index(segment))


def unreadable_mask_items(low_indices, segments, already_masked_indices):
    """Mask items (same shape the PII bridge produces) for low-confidence segments.

    A segment that is already masked for PII is skipped, so each segment is blacked out and
    replaced exactly once and the more specific PII label wins."""
    by_index = {ConfidencePolicy._index(segments, s): s for s in segments}
    return [{"segment_index": i, "label": UNREADABLE_LABEL,
             "bounding_box": by_index[i]["bounding_box"]}
            for i in sorted(set(low_indices) - set(already_masked_indices))]


# Short names used by fallbacks and older code, mapped to the backend's canonical labels so the
# outgoing text always says [REDACTED:phone_number], never [REDACTED:phone].
LABEL_ALIASES = {
    "phone": "phone_number", "mobile": "phone_number", "tel": "phone_number",
    "telephone": "phone_number", "card": "credit_debit_card", "credit_card": "credit_debit_card",
    "zip": "postcode", "pincode": "postcode", "pin": "postcode",
}


def placeholder_for(label):
    """Text placeholder for a masked segment.

    UNREADABLE stays "[UNREADABLE]". PII labels use the backend's own "[REDACTED:<label>]" form,
    which backend.main.detect_all_pii masks with spaces before scanning, so placeholders are never
    re-detected. Labels merged with "+" become "_" to match the backend's placeholder pattern."""
    if label == UNREADABLE_LABEL:
        return f"[{UNREADABLE_LABEL}]"
    label = LABEL_ALIASES.get(label.strip().lower(), label)
    return "[REDACTED:" + label.replace("+", "_") + "]"
