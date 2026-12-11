"""TEST-ONLY stand-in used when the real EasyOCR module cannot be imported."""
class EasyOCRDetector:
    def __init__(self, languages=None, gpu=False):
        pass

    def detect(self, image_path):
        raise RuntimeError("fake detector: tests replace OCRPipeline.extract_text")
