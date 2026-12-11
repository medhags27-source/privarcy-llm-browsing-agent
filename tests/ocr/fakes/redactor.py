"""TEST-ONLY approximation of the black-box redactor, used only if the real module is missing."""
import cv2


class ImageRedactor:
    def __init__(self, method="black", padding=3):
        self.method, self.padding = method, padding

    def _get_coordinates(self, box, shape):
        xs = [int(p[0]) for p in box]
        ys = [int(p[1]) for p in box]
        h, w = shape[:2]
        return (max(0, min(xs) - self.padding), max(0, min(ys) - self.padding),
                min(w - 1, max(xs) + self.padding), min(h - 1, max(ys) + self.padding))


def redact_image(image_path, detections, output_path, method="black"):
    image = cv2.imread(str(image_path))
    r = ImageRedactor(method)
    for d in detections:
        x1, y1, x2, y2 = r._get_coordinates(d["bounding_box"], image.shape)
        image[y1:y2 + 1, x1:x2 + 1] = 0
    cv2.imwrite(str(output_path), image)
