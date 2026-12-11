
import cv2


class ImageRedactor:
    """
    Redacts OCR bounding-box regions.

    Black masking is recommended for privacy-sensitive data.
    """

    def __init__(self, method="black", padding=3):

        supported_methods = {"black", "blur"}

        if method not in supported_methods:
            raise ValueError(
                f"Unsupported redaction method: {method}"
            )

        self.method = method
        self.padding = padding

    def _get_coordinates(self, bounding_box, image_shape):
        """
        Convert polygon coordinates into a clipped rectangle.
        """

        height, width = image_shape[:2]

        if len(bounding_box) < 4:
            raise ValueError("Invalid OCR bounding polygon")

        points = [
            (float(point[0]), float(point[1]))
            for point in bounding_box
        ]

        x_min = int(min(p[0] for p in points)) - self.padding
        y_min = int(min(p[1] for p in points)) - self.padding
        x_max = int(max(p[0] for p in points)) + self.padding
        y_max = int(max(p[1] for p in points)) + self.padding

        x_min = max(0, min(x_min, width - 1))
        y_min = max(0, min(y_min, height - 1))
        x_max = max(0, min(x_max, width - 1))
        y_max = max(0, min(y_max, height - 1))

        if x_max < x_min or y_max < y_min:
            raise ValueError("Invalid bounding-box coordinates")

        return x_min, y_min, x_max, y_max

    def redact_box(self, image, bounding_box):

        x_min, y_min, x_max, y_max = self._get_coordinates(
            bounding_box,
            image.shape
        )

        if self.method == "black":

            cv2.rectangle(
                image,
                (x_min, y_min),
                (x_max, y_max),
                (0, 0, 0),
                thickness=-1
            )

        elif self.method == "blur":

            region = image[
                y_min:y_max + 1,
                x_min:x_max + 1
            ]

            if region.size > 0:
                blurred = cv2.GaussianBlur(
                    region,
                    (31, 31),
                    0
                )

                image[
                    y_min:y_max + 1,
                    x_min:x_max + 1
                ] = blurred

        return image

    def redact_detections(self, image, detections):

        for detection in detections:

            bounding_box = detection["bounding_box"]

            self.redact_box(
                image,
                bounding_box
            )

        return image


def redact_image(
    image_path,
    detections,
    output_path,
    method="black",
    padding=3
):

    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(
            f"Could not load image: {image_path}"
        )

    redactor = ImageRedactor(
        method=method,
        padding=padding
    )

    redactor.redact_detections(
        image,
        detections
    )

    success = cv2.imwrite(
        str(output_path),
        image
    )

    if not success:
        raise IOError(
            f"Could not save redacted image: {output_path}"
        )


if __name__ == "__main__":
    print("ImageRedactor module loaded successfully.")
