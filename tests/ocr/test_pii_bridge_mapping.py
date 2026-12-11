"""tests/ocr/test_pii_bridge_mapping.py - unittest style, so pytest runs it too."""
import unittest

from ml.pii_detector.ocr.pii_bridge import OCRPIIBridge

BOX = lambda n: [[n, 0], [n + 9, 0], [n + 9, 5], [n, 5]]
# text: "Mail a@b.co now\nCall 98765"  -> segments with exact offsets
SEGS = [
    {"index": 0, "text": "Mail", "start": 0, "end": 4, "bounding_box": BOX(0)},
    {"index": 1, "text": "a@b.co", "start": 5, "end": 11, "bounding_box": BOX(10)},
    {"index": 2, "text": "now", "start": 12, "end": 15, "bounding_box": BOX(20)},
    {"index": 3, "text": "Call", "start": 16, "end": 20, "bounding_box": BOX(30)},
    {"index": 4, "text": "98765", "start": 21, "end": 26, "bounding_box": BOX(40)},
]


def span(start, end, label="email"):
    return {"start": start, "end": end, "label": label}


class MapSpansToSegments(unittest.TestCase):
    def test_exact_single_segment(self):
        out = OCRPIIBridge.map_spans_to_segments(SEGS, [span(5, 11)])
        self.assertEqual(len(out), 1)
        self.assertEqual({k: out[0][k] for k in ("segment_index", "label", "bounding_box")},
                         {"segment_index": 1, "label": "email", "bounding_box": SEGS[1]["bounding_box"]})
        self.assertEqual(out[0]["pii_confidence"], 1.0)

    def test_span_across_multiple_segments_and_lines(self):
        out = OCRPIIBridge.map_spans_to_segments(SEGS, [span(12, 26, "street_address")])
        self.assertEqual([m["segment_index"] for m in out], [2, 3, 4])

    def test_partial_overlap_masks_whole_segment(self):
        out = OCRPIIBridge.map_spans_to_segments(SEGS, [span(7, 9)])
        self.assertEqual([m["segment_index"] for m in out], [1])

    def test_overlapping_spans_keep_both_labels_without_duplicates(self):
        out = OCRPIIBridge.map_spans_to_segments(SEGS, [span(5, 11), span(5, 11), span(4, 12, "user_name")])
        self.assertEqual(sorted((m["segment_index"], m["label"]) for m in out),
                         [(1, "email"), (1, "user_name")])   # span 4-12 is half-open: touches segment 1 only

    def test_span_end_is_exclusive_at_segment_boundary(self):
        out = OCRPIIBridge.map_spans_to_segments(SEGS, [span(3, 13, "user_name")])
        self.assertEqual([m["segment_index"] for m in out], [0, 1, 2])   # 3<4 touches seg 0; 13>12 touches seg 2

    def test_no_spans_gives_empty_list(self):
        self.assertEqual(OCRPIIBridge.map_spans_to_segments(SEGS, []), [])

    def test_span_touching_only_separator_fails_closed(self):
        with self.assertRaises(ValueError):
            OCRPIIBridge.map_spans_to_segments(SEGS, [span(4, 5)])

    def test_one_unmappable_span_among_good_ones_fails_closed(self):
        with self.assertRaises(ValueError):
            OCRPIIBridge.map_spans_to_segments(SEGS, [span(5, 11), span(27, 30)])

    def test_malformed_spans_fail_closed(self):
        for bad in [span(5, 5), span(-1, 4), {"start": True, "end": 4, "label": "x"},
                    {"start": 1, "end": 4}, {"start": 1, "end": 4, "label": "  "}, {"start": "1", "end": 4, "label": "x"}]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                OCRPIIBridge.map_spans_to_segments(SEGS, [bad])

    def test_malformed_segments_fail_closed(self):
        broken = [dict(SEGS[0], index=3)]
        with self.assertRaises(ValueError):
            OCRPIIBridge.map_spans_to_segments(broken, [span(0, 4)])
        with self.assertRaises(ValueError):
            OCRPIIBridge.map_spans_to_segments([dict(SEGS[0], bounding_box=None)], [span(0, 4)])

    def test_error_message_has_offsets_not_text(self):
        with self.assertRaises(ValueError) as ctx:
            OCRPIIBridge.map_spans_to_segments(SEGS, [span(4, 5, "email")])
        self.assertNotIn("a@b.co", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
