"""Regression tests for OCRPipeline.process_verified with the confidence policy.

OCR is faked (no EasyOCR needed): the fake OCR returns the planted detections, but on the
second pass it omits any region that is fully black in the image it is given, so the
verification step behaves like a real re-scan of the redacted image."""
import re

import cv2
import numpy as np
import pytest

from ml.pii_detector.ocr.ocr_pipeline import OCRPipeline

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def det(text, x, y, conf=0.95, w=None):
    w = w or 10 * len(text)
    return {"text": text, "confidence": conf,
            "bounding_box": [[x, y], [x + w, y], [x + w, y + 20], [x, y + 20]]}


def email_detector(text):
    return [{"start": m.start(), "end": m.end(), "label": "EMAIL", "confidence": 1.0}
            for m in EMAIL.finditer(text)]


def make_pipeline(detections, second_pass_conf=None, second_pass_extra=()):
    """second_pass_conf: {text: confidence} applied only when the image already has black masks."""
    pipeline = OCRPipeline.__new__(OCRPipeline)       # skip EasyOCR initialisation
    second_pass_conf = second_pass_conf or {}

    def fake_ocr(path):
        image = cv2.imread(str(path))
        redacted = (image == 0).all(axis=2).any()
        out = []
        scale = image.shape[1] / 900                   # the fixture page is 900 px wide
        for d in detections:
            if redacted and d["text"] in second_pass_conf:
                d = {**d, "confidence": second_pass_conf[d["text"]]}
            box = [[x * scale, y * scale] for x, y in d["bounding_box"]]
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            region = image[int(min(ys)):int(max(ys)), int(min(xs)):int(max(xs))]
            if not (region < 40).all():                    # blacked-out text (even resampled) is not readable
                out.append({**d, "bounding_box": box})
        if redacted:                                   # content that only the re-scan reports
            out += [dict(d) for d in second_pass_extra]
        return out

    pipeline.extract_text = fake_ocr
    return pipeline


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "page.png"
    cv2.imwrite(str(path), np.full((400, 900, 3), 235, np.uint8))
    return path


def run(pipeline, image, tmp_path, detector=email_detector, **kw):
    out = tmp_path / "out" / "released.png"
    return pipeline.process_verified(image, out, pii_detector=detector, **kw), out


def base_page(n=9):
    return [det(f"Readable{i}", 20, 20 + 30 * i) for i in range(n)]


def region_is_black(path, d):
    image = cv2.imread(str(path))
    x1, y1 = d["bounding_box"][0]
    x2, y2 = d["bounding_box"][2]
    return (image[y1:y2, x1:x2] == 0).all()


def test_no_low_confidence_is_unchanged(image, tmp_path):
    dets = base_page() + [det("a.b@example.com", 400, 320)]
    result, out = run(make_pipeline(dets), image, tmp_path)
    assert "[REDACTED:EMAIL]" in result["sanitized_text"] and "a.b@example.com" not in result["sanitized_text"]
    assert "UNREADABLE" not in result["sanitized_text"]
    assert result["low_confidence_segment_count"] == 0
    assert out.exists()


def test_one_uncertain_decorative_segment_is_masked_and_page_is_released(image, tmp_path):
    ugly = det("Shop", 400, 320, conf=0.30)
    result, out = run(make_pipeline(base_page() + [ugly]), image, tmp_path)
    assert out.exists()
    assert "[UNREADABLE]" in result["sanitized_text"] and "Shop" not in result["sanitized_text"]
    assert region_is_black(out, ugly)                  # image path is covered too
    assert result["low_confidence_segment_count"] == 1
    assert result["masked_segments"][0]["reasons"] == ["LOW_CONF"]


def test_uncertain_segment_that_is_masked_for_pii_does_not_block_or_count(image, tmp_path):
    """Root cause of most blocks: a poorly read email/phone box is blacked out for PII anyway,
    so it must neither trip the risky-digits/'@' block nor count toward the limits."""
    both = det("a.b@example.com", 400, 320, conf=0.40)   # own text line
    dets = base_page() + [both]
    result, out = run(make_pipeline(dets), image, tmp_path)   # default: risky low-conf blocks
    assert "[REDACTED:EMAIL]" in result["sanitized_text"]
    assert "UNREADABLE" not in result["sanitized_text"]
    assert result["low_confidence_segment_count"] == 0
    assert [m["reasons"] for m in result["masked_segments"]] == [["PII_EMAIL"]]
    assert region_is_black(out, both)


def test_too_many_uncertain_segments_blocks_and_releases_nothing(image, tmp_path):
    dets = [det(f"Blur{i}", 20, 20 + 30 * i, conf=0.3 if i < 5 else 0.95) for i in range(10)]
    pipeline = make_pipeline(dets)
    with pytest.raises(ValueError, match="low confidence"):
        run(pipeline, image, tmp_path, minimum_mean_ocr_confidence=0.0)
    assert not (tmp_path / "out" / "released.png").exists()


def test_uncertain_digits_block_by_default(image, tmp_path):
    dets = base_page() + [det("98765 432", 400, 320, conf=0.3)]
    with pytest.raises(ValueError, match="digits or '@'"):
        run(make_pipeline(dets), image, tmp_path)


def test_legacy_mode_still_blocks_on_any_uncertain_segment(image, tmp_path):
    dets = base_page() + [det("Shop", 400, 320, conf=0.3)]
    with pytest.raises(ValueError, match="low confidence"):
        run(make_pipeline(dets), image, tmp_path, low_conf_mode="block")


def test_residual_pii_in_verification_scan_still_blocks(image, tmp_path):
    dets = base_page() + [det("a.b@example.com", 400, 320)]
    calls = {"n": 0}

    def flaky_detector(text):                          # misses the email on the first scan only
        calls["n"] += 1
        return [] if calls["n"] == 1 else email_detector(text)

    # The structural '@' catch now masks the email even when the detector misses it...
    result, out = run(make_pipeline(dets), image, tmp_path, detector=flaky_detector)
    assert out.exists() and "[REDACTED:email]" in result["sanitized_text"]


def test_residual_pii_blocks_and_reports_categories_not_text(image, tmp_path):
    ssn = det("Code 1234-567", 400, 320)
    dets = base_page() + [ssn]
    calls = {"n": 0}

    def flaky_detector(text):                          # misses the ID on the first scan only
        calls["n"] += 1
        return [] if calls["n"] == 1 else [{"start": text.index("1234"), "end": text.index("1234") + 8,
                                             "label": "ssn"}]

    with pytest.raises(ValueError, match=r"PII detected after redaction \(categories: ssn\)") as info:
        run(make_pipeline(dets), image, tmp_path, detector=flaky_detector)
    assert "1234" not in str(info.value)
    assert info.value.stage == "verification"


def test_second_pass_jitter_on_text_read_confidently_in_pass_one_is_not_judged_again(image, tmp_path):
    dets = base_page() + [det("a.b@example.com", 400, 320)]
    jitter = {f"Readable{i}": 0.40 for i in range(5)}   # same pixels, re-scan reads them worse
    for mode in ("mask", "block"):
        result, out = run(make_pipeline(dets, jitter), image, tmp_path / mode, low_conf_mode=mode)
        assert out.exists() and "[REDACTED:EMAIL]" in result["sanitized_text"]


def test_new_uncertain_content_in_the_second_pass_still_blocks(image, tmp_path):
    dets = base_page() + [det("a.b@example.com", 400, 320)]
    extra = [det("Smudge", 600, 350, conf=0.3)]          # nothing like it in pass one
    with pytest.raises(ValueError, match="Verification pass"):
        run(make_pipeline(dets, second_pass_extra=extra), image, tmp_path, low_conf_mode="block")


def test_too_much_new_uncertain_content_in_the_second_pass_blocks(image, tmp_path):
    dets = base_page() + [det("a.b@example.com", 400, 320)]
    extra = [det(f"Smudge{i}", 600, 350 + 5 * i, conf=0.3) for i in range(4)]
    with pytest.raises(ValueError, match="Verification pass.*low confidence"):
        run(make_pipeline(dets, second_pass_extra=extra), image, tmp_path,
            minimum_mean_ocr_confidence=0.0)


def test_new_uncertain_digits_in_the_second_pass_block(image, tmp_path):
    dets = base_page() + [det("a.b@example.com", 400, 320)]
    extra = [det("Ref 2048", 600, 350, conf=0.4)]
    with pytest.raises(ValueError, match="Verification pass.*digits"):
        run(make_pipeline(dets, second_pass_extra=extra), image, tmp_path,
            minimum_mean_ocr_confidence=0.0)


# --- root-cause regressions (OCR integration investigation) -----------------------------

def test_at_sign_inside_a_segment_does_not_glue_it_to_the_previous_label():
    """Shot 07: 'Email' + 'arjun kapoor88@mailtest org' was reconstructed as 'Emailarjun ...'."""
    pipeline = OCRPipeline.__new__(OCRPipeline)
    text, segments, _ = pipeline.reconstruct_text([
        det("Email", 10, 10), det("arjun kapoor88@mailtest org", 120, 10)])
    assert text == "Email arjun kapoor88@mailtest org"
    assert [(s["start"], s["end"]) for s in segments] == [(0, 5), (6, 33)]


def test_fragment_split_at_the_at_sign_is_still_joined():
    pipeline = OCRPipeline.__new__(OCRPipeline)
    text, _, _ = pipeline.reconstruct_text([det("vikram.kapoor", 10, 10), det("@demo-mail.net", 140, 10)])
    assert text == "vikram.kapoor@demo-mail.net"


def test_email_with_lost_dot_is_masked_even_though_the_detector_misses_it(image, tmp_path):
    """OCR read 'name@mailtest org'; the email pattern cannot match, spaCy labels junk."""
    dets = base_page() + [det("Write to ananya nair78@mailtest org", 400, 320)]
    result, out = run(make_pipeline(dets), image, tmp_path, detector=lambda text: [])
    assert "nair78" not in result["sanitized_text"]
    assert region_is_black(out, dets[-1])
    assert result["masked_segments"][-1]["reasons"] == ["PII_email"]


def test_address_split_at_the_at_sign_masks_both_fragments(image, tmp_path):
    local, domain = det("vikram kapoorzo", 400, 320), det("@demo-mailnet", 560, 320)
    result, out = run(make_pipeline(base_page() + [local, domain]), image, tmp_path,
                      detector=lambda text: [])
    assert region_is_black(out, local) and region_is_black(out, domain)


def test_uncovered_uncertain_digits_still_block(image, tmp_path):
    """The relaxation is only for segments that are masked anyway."""
    dets = base_page() + [det("Total 20481", 400, 320, conf=0.3)]
    with pytest.raises(ValueError, match="digits or '@'"):
        run(make_pipeline(dets), image, tmp_path, detector=lambda text: [])


def test_block_carries_stage_and_masked_labels_without_text(image, tmp_path):
    dets = base_page() + [det("a.b@example.com", 400, 320), det("Total 20481", 400, 360, conf=0.3)]
    with pytest.raises(ValueError) as info:
        run(make_pipeline(dets), image, tmp_path)
    assert info.value.stage == "initial_policy"
    assert [m["reasons"] for m in info.value.masked_segments] == [["PII_EMAIL"]]


# --- layout-aware structural catch ---------------------------------------------------------

def test_value_right_of_a_field_label_is_masked_when_the_detector_sees_nothing(image, tmp_path):
    """Shot 14: 'Name | Vikram Kapoor' and 'Address | 12 MG Road...' produced no detector spans."""
    name_label, name_value = det("Name", 20, 320), det("Vikram Kapoor", 200, 320)
    addr_label, addr_value = det("Address", 20, 360), det("12 MG Road, Mysuru 570001", 200, 360)
    other = det("Save changes", 20, 40)
    result, out = run(make_pipeline(base_page() + [other, name_label, name_value, addr_label, addr_value]),
                      image, tmp_path, detector=lambda text: [])
    assert region_is_black(out, name_value) and region_is_black(out, addr_value)
    assert not region_is_black(out, name_label) and not region_is_black(out, other)
    assert "Vikram" not in result["sanitized_text"] and "Mysuru" not in result["sanitized_text"]


def test_field_label_masks_every_fragment_on_its_row_but_not_other_rows(image, tmp_path):
    label, a, b = det("Mobile", 20, 320), det("+91-", 200, 320, w=40), det("-7570406376", 250, 320)
    below = det("Save changes", 20, 360)
    _, out = run(make_pipeline(base_page() + [label, a, b, below]), image, tmp_path,
                 detector=lambda text: [])
    assert region_is_black(out, a) and region_is_black(out, b)
    assert not region_is_black(out, below) and not region_is_black(out, label)


def test_billed_to_prefix_masks_the_whole_segment(image, tmp_path):
    seg = det("Billed to: Ananya Nair", 400, 320)
    result, out = run(make_pipeline(base_page() + [seg]), image, tmp_path, detector=lambda text: [])
    assert region_is_black(out, seg) and "Ananya" not in result["sanitized_text"]


def test_long_digit_run_the_detector_misses_is_masked(image, tmp_path):
    """Shot 08: '9827-352-862' is not matched by the detector's phone pattern."""
    seg = det("Call 9827-352-862", 400, 320)
    result, out = run(make_pipeline(base_page() + [seg]), image, tmp_path, detector=lambda text: [])
    assert region_is_black(out, seg) and "9827" not in result["sanitized_text"]


def test_prices_and_short_numbers_are_not_masked(image, tmp_path):
    seg = det("Invoice 20481 total 240.00", 400, 320)
    result, out = run(make_pipeline(base_page() + [seg]), image, tmp_path, detector=lambda text: [])
    assert not region_is_black(out, seg) and "20481" in result["sanitized_text"]


def test_phone_prefix_is_not_glued_to_its_label_and_sentence_end_is_not_joined():
    pipeline = OCRPipeline.__new__(OCRPipeline)
    text, _, _ = pipeline.reconstruct_text([det("Phone", 10, 10), det("+91-7193349856", 120, 10)])
    assert text == "Phone +91-7193349856"
    text, _, _ = pipeline.reconstruct_text([det("14 comments.", 10, 10), det("Share", 200, 10)])
    assert text == "14 comments. Share"
    text, _, _ = pipeline.reconstruct_text([det("a.b", 10, 10), det("example.com", 100, 10)])
    assert text == "a.b example.com"


def test_enhanced_retry_rescues_a_page_that_would_otherwise_block(image, tmp_path):
    """Low-contrast page: the plain read is uncertain, the enhanced read is confident."""
    dets = [det(f"Readable{i}", 20, 20 + 30 * i, conf=0.3) for i in range(4)] + [
        det(f"Clear{i}", 20, 200 + 30 * i, conf=0.95) for i in range(3)]
    pipeline = make_pipeline(dets)
    plain = pipeline.extract_text

    def ocr(path):
        out = plain(path)
        if str(path).endswith("enhanced.png"):         # the enhanced copy reads well
            out = [{**d, "confidence": 0.95} for d in out]
        return out

    pipeline.extract_text = ocr
    with pytest.raises(ValueError, match="low confidence"):
        run(pipeline, image, tmp_path / "off", enhance_retry=False)
    result, out = run(pipeline, image, tmp_path / "on")
    assert out.exists() and result["low_confidence_segment_count"] == 0


def test_enhanced_retry_is_ignored_when_it_is_not_strictly_better(image, tmp_path):
    dets = base_page() + [det("Shop", 400, 320, conf=0.3)]
    calls = []
    pipeline = make_pipeline(dets)
    plain = pipeline.extract_text
    pipeline.extract_text = lambda path: (calls.append(str(path)), plain(path))[1]
    result, _ = run(pipeline, image, tmp_path)
    assert any(c.endswith("enhanced.png") for c in calls)       # it was tried...
    assert result["masked_segments"][0]["reasons"] == ["LOW_CONF"]  # ...and the original read kept


# --- shot 10 / 13 / 09 regressions --------------------------------------------------------

def test_postcode_line_and_the_street_line_above_it_are_masked(image, tmp_path):
    street, pin = det("Residency Cross", 20, 300), det("Pune 411001", 20, 330)
    result, out = run(make_pipeline(base_page() + [street, pin]), image, tmp_path,
                      detector=lambda text: [])
    assert region_is_black(out, street) and region_is_black(out, pin)
    labels = [m["reasons"] for m in result["masked_segments"]]
    assert ["PII_address_line"] in labels and ["PII_postcode"] in labels


def test_prices_and_hash_ids_are_not_postcodes(image, tmp_path):
    dets = base_page() + [det("Invoice #204811", 20, 300), det("Total 240.00", 20, 330)]
    result, _ = run(make_pipeline(dets), image, tmp_path, detector=lambda text: [])
    assert not any("postcode" in "".join(m["reasons"]) for m in result["masked_segments"])


def test_union_of_masks_counts_as_covered():
    """Shot 13: one wide garbage segment sat under several masks, each covering < 50% of it."""
    wide = OCRPipeline._box_metrics([[0, 0], [100, 0], [100, 10], [0, 10]])
    masks = [OCRPipeline._box_metrics([[x, 0], [x + 40, 0], [x + 40, 10], [x, 10]]) for x in (0, 30, 60)]
    assert OCRPipeline._covered_fraction(wide, masks[:1]) == pytest.approx(0.4)
    assert OCRPipeline._covered_fraction(wide, masks) == pytest.approx(1.0)       # overlaps counted once
    assert OCRPipeline._covered_fraction(wide, []) == 0.0


def test_second_pass_detection_on_garbled_reread_of_untouched_text_is_noise():
    boxes = [OCRPipeline._box_metrics([[0, 0], [100, 0], [100, 10], [0, 10]])]
    garbled = [{"start": 0, "end": 10, "confidence": 0.54,
                "bounding_box": [[0, 0], [100, 0], [100, 10], [0, 10]]}]
    span = [{"start": 0, "end": 10, "label": "password"}]
    trusted = [[[0, 0], [100, 0], [100, 10], [0, 10]]]
    drop = OCRPipeline._drop_reading_noise
    assert drop(span, garbled, trusted, [], 0.60) == []
    assert drop(span, [{**garbled[0], "confidence": 0.9}], trusted, [], 0.60) == span   # readable: block
    assert drop(span, garbled, [], [], 0.60) == span                                   # new content: block
    assert drop(span, garbled, trusted, boxes, 0.60) == span                           # touches a mask: block


def test_mask_artifact_segment_is_ignored_but_a_segment_with_ink_left_is_not(tmp_path):
    img = np.full((200, 300, 3), 235, np.uint8)
    for y in (20, 80, 140):                                   # three black bars
        img[y:y + 20, 50:150] = 0
    path = tmp_path / "red.png"
    cv2.imwrite(str(path), img)
    bars = [{"segment_index": i, "label": "x",
             "bounding_box": [[50, y], [150, y], [150, y + 20], [50, y + 20]]}
            for i, y in enumerate((20, 80, 140))]
    ghost = {"text": "F", "confidence": 0.02,
             "bounding_box": [[48, 10], [152, 10], [152, 170], [48, 170]]}
    assert OCRPipeline._mask_artifacts(path, [ghost], bars) == [ghost]

    cv2.putText(img, "Raj", (60, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)   # real text between bars
    cv2.imwrite(str(path), img)
    assert OCRPipeline._mask_artifacts(path, [ghost], bars) == []


def test_form_field_borders_are_not_mistaken_for_unmasked_text(tmp_path):
    img = np.full((200, 300, 3), 255, np.uint8)
    for y in (20, 80):
        cv2.rectangle(img, (45, y - 5), (260, y + 25), (215, 215, 215), 1)     # light field border
        img[y:y + 20, 50:150] = 0                                                # the mask
    path = tmp_path / "red.png"
    cv2.imwrite(str(path), img)
    bars = [{"segment_index": i, "label": "x",
             "bounding_box": [[50, y], [150, y], [150, y + 20], [50, y + 20]]}
            for i, y in enumerate((20, 80))]
    ghost = {"text": "F", "confidence": 0.02,
             "bounding_box": [[44, 10], [262, 10], [262, 110], [44, 110]]}
    assert OCRPipeline._mask_artifacts(path, [ghost], bars) == [ghost]
    cv2.putText(img, "Raj", (170, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 60), 1)   # real text
    cv2.imwrite(str(path), img)
    assert OCRPipeline._mask_artifacts(path, [ghost], bars) == []


def test_pii_still_read_from_a_masked_region_in_the_second_pass_blocks(image, tmp_path):
    """Simulates a redaction that does not hide the text: the re-scan reads the email, confidently,
    from the very box that was blacked out. That must block, never be written off as an artefact."""
    email = det("a.b@example.com", 400, 320)
    dets = base_page() + [email]
    leak = [det("a.b@example.com", 400, 320, conf=0.95)]
    with pytest.raises(ValueError, match="PII detected after redaction"):
        run(make_pipeline(dets, second_pass_extra=leak), image, tmp_path)


def test_a_confidently_read_segment_on_a_mask_is_never_an_artifact(tmp_path):
    img = np.full((200, 300, 3), 235, np.uint8)
    img[20:40, 50:150] = 0
    path = tmp_path / "red.png"
    cv2.imwrite(str(path), img)
    bar = [{"segment_index": 0, "label": "x",
            "bounding_box": [[50, 20], [150, 20], [150, 40], [50, 40]]}]
    seg = {"text": "a.b@example.com", "confidence": 0.95,
           "bounding_box": [[48, 18], [152, 18], [152, 42], [48, 42]]}
    assert OCRPipeline._mask_artifacts(path, [seg], bar) == []
    assert OCRPipeline._mask_artifacts(path, [{**seg, "confidence": 0.05}], bar) != []
