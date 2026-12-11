import sys
import json
import easyocr


class EasyOCRDetector:
    """
    Reusable EasyOCR detector.

    The OCR model is initialized once and can then
    be reused for multiple images.
    """

    def __init__(self, languages=None, gpu=False):
        """
        Initialize EasyOCR.

        Args:
            languages: Languages EasyOCR should recognize.
            gpu: Whether to use GPU acceleration.
        """

        if languages is None:
            languages = ["en"]

        self.reader = easyocr.Reader(
            languages,
            gpu=gpu
        )

    def detect(self, image_path):
        """
        Run OCR on an image.

        Returns:
            List of dictionaries containing:
            - text
            - bounding_box
            - confidence
        """

        results = self.reader.readtext(image_path)

        detections = []

        for bounding_box, text, confidence in results:

            clean_box = [
                [int(point[0]), int(point[1])]
                for point in bounding_box
            ]

            detections.append({
                "text": text,
                "bounding_box": clean_box,
                "confidence": float(confidence)
            })

        return detections


def save_results(detections, output_path):
    """
    Save OCR detections as JSON.
    """

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            detections,
            file,
            indent=4,
            ensure_ascii=False
        )


def main():

    if len(sys.argv) < 2:
        print("Usage:")
        print(
            "python easyocr_detector.py "
            "<image_path> [output_json]"
        )
        return

    image_path = sys.argv[1]

    # Optional JSON output path.
    output_path = None

    if len(sys.argv) >= 3:
        output_path = sys.argv[2]

    print(f"\nRunning EasyOCR on: {image_path}\n")

    detector = EasyOCRDetector(gpu=False)

    detections = detector.detect(image_path)

    if not detections:
        print("No text detected.")
        return

    print(f"Detected {len(detections)} text regions:\n")

    for i, detection in enumerate(detections, start=1):

        print(f"Detection {i}")
        print(f"  Text        : {detection['text']}")
        print(f"  Bounding box: {detection['bounding_box']}")
        print(f"  Confidence  : {detection['confidence']:.4f}")
        print("-" * 50)

    if output_path:

        save_results(
            detections,
            output_path
        )

        print(f"\nOCR results saved to: {output_path}")


if __name__ == "__main__":
    main()