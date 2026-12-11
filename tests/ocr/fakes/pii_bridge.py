"""TEST-ONLY approximation of OCRPIIBridge, used only if the real module is missing."""
class OCRPIIBridge:
    @staticmethod
    def map_spans_to_segments(segments, spans):
        mapped = []
        for span in spans:
            for seg in segments:
                if seg["start"] < span["end"] and span["start"] < seg["end"]:
                    mapped.append({"segment_index": seg["index"], "label": span["label"],
                                   "bounding_box": seg["bounding_box"]})
        return mapped
