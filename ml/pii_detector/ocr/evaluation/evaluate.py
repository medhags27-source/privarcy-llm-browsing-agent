"""Evaluation harness for the OCR + privacy pipeline.

Runs the pipeline on every screenshot in ground_truth.json and reports:
  - block rate (overall, and on screenshots that contain no PII)
  - PII protected: text path, image path, and overall
  - surviving PII (which items, which path)
  - masked uncertain segments and false redactions

Usage:
    python evaluate.py --pipeline selftest --detector regex     # check the harness itself
    python evaluate.py --pipeline real --detector regex         # baseline with the regex mock
    python evaluate.py --pipeline real --detector medha         # same screenshots, her detector
    python evaluate.py --pipeline real --detector regex --split test

Wiring your pipeline: edit run_real_pipeline() below. It must return a dict:
    {
      "blocked": bool,
      "block_reason": str | None,
      "sanitized_text": str,           # the exact text that would be sent to the LLM
      "masked": [ {"bbox": [x, y, w, h], "reasons": ["LOW_CONF", "PII_EMAIL", ...]}, ... ],
    }
bbox is in pixels of the original screenshot (axis-aligned box around the region you blacked out).
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from detectors import DETECTORS

HERE = Path(__file__).parent
RESULTS = HERE / "results"
CONFIG = {}   # filled from the command line in main
IMAGE_COVER_MIN = 0.90   # a planted PII box counts as image-redacted if >=90% is covered
FALSE_REDACTION_OVERLAP = 0.10   # a masked box with <10% overlap with any PII box is a false redaction


# ---------------------------------------------------------------- pipeline adapters
_PIPELINE = None


def _load_pipeline():
    """Import and build your OCRPipeline once. Configure with CLI flags (see main)."""
    global _PIPELINE
    if _PIPELINE is not None:
        return _PIPELINE
    import hashlib
    import importlib
    import sys

    sys.path.insert(0, str(Path(CONFIG["project_root"]).resolve()))
    module_name, cls_name = CONFIG["pipeline_import"].split(":")
    pipeline = getattr(importlib.import_module(module_name), cls_name)(gpu=False)

    if CONFIG["cache_tag"]:
        # EasyOCR on CPU is the slow part. Cache its output by image-bytes hash so that
        # threshold sweeps re-run only the policy code. Change --cache-tag whenever the
        # EasyOCR settings or preprocessing change, otherwise you will read stale results.
        cache_dir = RESULTS / "ocr_cache" / CONFIG["cache_tag"]
        cache_dir.mkdir(parents=True, exist_ok=True)
        original = pipeline.extract_text

        def cached_extract(image_path):
            f = cache_dir / (hashlib.sha1(Path(image_path).read_bytes()).hexdigest() + ".json")
            if f.exists():
                return json.loads(f.read_text())
            detections = original(image_path)
            f.write_text(json.dumps(detections, default=lambda o: o.tolist()
                                    if hasattr(o, "tolist") else float(o)))
            return detections

        pipeline.extract_text = cached_extract
    _PIPELINE = pipeline
    return pipeline


def _masked_boxes_from_image(original_path, redacted_path, reported=()):
    """process_verified() reports only a count of redacted segments, so recover the blacked-out
    regions from the pixels: pure-black in the output that was not pure-black in the input.
    This also means image coverage is measured on what was really written to disk."""
    import cv2
    orig, out = cv2.imread(str(original_path)), cv2.imread(str(redacted_path))
    if orig is None or out is None or orig.shape != out.shape:
        raise ValueError("could not compare original and redacted images")
    new_black = ((out == 0).all(axis=2) & ~(orig == 0).all(axis=2)).astype(np.uint8)
    new_black = cv2.dilate(new_black, np.ones((3, 3), np.uint8))   # bridge 1px gaps between masks
    n, _, stats, _ = cv2.connectedComponentsWithStats(new_black, connectivity=8)
    boxes = []
    for x, y, w, h, area in stats[1:]:
        if area < 20:
            continue
        reasons = set()
        for seg in reported:   # attribute this black region to the segments the pipeline masked in it
            pts = np.array(seg["bounding_box"], dtype=float)
            cx, cy = pts[:, 0].mean(), pts[:, 1].mean()
            if x <= cx <= x + w and y <= cy <= y + h:
                reasons.update(seg["reasons"])
        boxes.append({"bbox": [int(x), int(y), int(w), int(h)],
                      "reasons": sorted(reasons) or ["UNATTRIBUTED"]})
    return boxes


def run_real_pipeline(image_path, detector):
    """Run OCRPipeline.process_verified on one screenshot and normalise the result.

    A ValueError from the pipeline is its intentional fail-closed block. Any other exception
    propagates to evaluate(), which records it as an error (and counts the page as blocked)."""
    pipeline = _load_pipeline()

    use_backend = CONFIG["detector_name"] == "medha"
    if use_backend:   # Medha's real detector + REDACT/WARN/IGNORE policy, via the adapter
        from ml.pii_detector.ocr.medha_adapter import final_text_gate, make_ocr_pii_detector
        pii_detector = make_ocr_pii_detector()
    else:
        def pii_detector(text):  # harness tuples (start, end, TYPE) -> pipeline span dicts
            return [{"start": s, "end": e, "label": t, "confidence": 1.0} for s, e, t in detector(text)]

    out_dir = RESULTS / "redacted" / CONFIG["detector_name"]
    out_path = out_dir / Path(image_path).name
    if out_path.exists():
        out_path.unlink()  # never read a stale output from an earlier run
    kwargs = {}
    if CONFIG["min_mean"] is not None:
        kwargs["minimum_mean_ocr_confidence"] = CONFIG["min_mean"]
    if CONFIG["min_seg"] is not None:
        kwargs["minimum_segment_ocr_confidence"] = CONFIG["min_seg"]
    for key in ("low_conf_mode", "max_low_conf_count_fraction", "max_low_conf_area_fraction",
                "block_on_risky_low_conf"):
        if CONFIG.get(key) is not None:
            kwargs[key] = CONFIG[key]     # only passed when set, so older pipelines keep working
    try:
        result = pipeline.process_verified(image_path, out_path, pii_detector=pii_detector, **kwargs)
    except ValueError as e:
        return {"blocked": True, "block_reason": _classify_block(str(e)) + ": " + str(e),
                "sanitized_text": "", "masked": []}
    sanitized_text = result["sanitized_text"]
    if use_backend:   # the exact outgoing text must also pass backend.main.sanitize_and_verify unchanged
        try:
            gate = final_text_gate(sanitized_text)
            if gate.changed:
                raise ValueError("Final gate found additional PII; image and text not verified")
            sanitized_text = gate.text
        except ValueError as e:
            if out_path.exists():
                out_path.unlink()
            return {"blocked": True, "block_reason": _classify_block(str(e)) + ": " + str(e),
                    "sanitized_text": "", "masked": []}
    return {"blocked": False, "block_reason": None,
            "sanitized_text": sanitized_text,
            "n_masked_uncertain": result.get("low_confidence_segment_count"),
            "masked": _masked_boxes_from_image(image_path, out_path, result.get("masked_segments", ()))}


def _classify_block(message):
    m = message.lower()
    for needle, label in (("warn:", "WARN_BLOCK"), ("final gate", "FINAL_GATE"),
                          ("does not map", "DETECTOR_SPAN"), ("malformed span", "DETECTOR_SPAN"),
                          ("low confidence", "LOW_CONF"), ("pii detected after redaction", "RESIDUAL_PII"),
                          ("pixel verification", "PIXEL_VERIFY"), ("could not be mapped", "UNMAPPED_PII"),
                          ("no unmasked", "NO_VERIFY_REGION"), ("no usable text", "NO_TEXT"),
                          ("confidence too low", "MEAN_CONF"), ("no readable", "NO_READABLE")):
        if needle in m:
            return label
    return "OTHER"


def run_selftest_pipeline(image_path, detector, gt_entry=None):
    """Fake pipeline used only to prove the metrics code works. It masks about 70% of
    planted PII and leaves the rest in the text, so the report should show leakage."""
    import zlib
    rng = np.random.default_rng(zlib.crc32(image_path.name.encode()))
    text_lines, masked = [], []
    for item in gt_entry["pii"]:
        if rng.random() < 0.7:
            x, y, w, h = item["bbox"]
            masked.append({"bbox": [x - 2, y - 2, w + 4, h + 4], "reasons": ["PII_" + item["type"]]})
            text_lines.append("[REDACTED]")
        else:
            text_lines.append(item["text"])
    text_lines.append("Place order Cancel")
    return {"blocked": False, "block_reason": None,
            "sanitized_text": "\n".join(text_lines), "masked": masked}


# ---------------------------------------------------------------- metrics
def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def text_survives(item, sanitized_text):
    """Return 'full', 'partial' or None: is the planted value recoverable from the outgoing text?"""
    hay, needle = norm(sanitized_text), norm(item["text"])
    if needle and needle in hay:
        return "full"
    digits = re.sub(r"\D", "", item["text"])
    if len(digits) >= 6 and any(digits[i:i + 6] in re.sub(r"\D", "", sanitized_text)
                                for i in range(len(digits) - 5)):
        return "partial"   # at least 6 consecutive digits leaked
    return None


def image_coverage(bbox, masked):
    x, y, w, h = bbox
    if w <= 0 or h <= 0:
        return 0.0
    canvas = np.zeros((h, w), dtype=bool)
    for m in masked:
        mx, my, mw, mh = m["bbox"]
        x0, y0 = max(x, mx), max(y, my)
        x1, y1 = min(x + w, mx + mw), min(y + h, my + mh)
        if x1 > x0 and y1 > y0:
            canvas[y0 - y:y1 - y, x0 - x:x1 - x] = True
    return float(canvas.mean())


def overlap_with_any_pii(mbox, pii_items):
    mx, my, mw, mh = mbox
    best = 0.0
    for it in pii_items:
        x, y, w, h = it["bbox"]
        x0, y0, x1, y1 = max(x, mx), max(y, my), min(x + w, mx + mw), min(y + h, my + mh)
        if x1 > x0 and y1 > y0 and mw * mh > 0:
            best = max(best, ((x1 - x0) * (y1 - y0)) / (mw * mh))
    return best


def evaluate(args):
    gt = json.loads((HERE / "ground_truth.json").read_text())
    detector = DETECTORS[args.detector]
    detector("Preflight check: jane.doe@example.com 9876543210")   # raises now if the detector is broken
    rows, items_out = [], []
    for entry in gt["screenshots"]:
        if args.split != "all" and entry["split"] != args.split:
            continue
        path = HERE / "screenshots" / entry["file"]
        t0 = time.time()
        try:
            if args.pipeline == "selftest":
                res = run_selftest_pipeline(path, detector, entry)
            else:
                res = run_real_pipeline(path, detector)
            error = None
        except NotImplementedError:
            raise
        except Exception as e:  # a crash must never count as "protected": treat as blocked and log it
            res = {"blocked": True, "block_reason": f"EXCEPTION: {e}", "sanitized_text": "", "masked": []}
            error = str(e)
        elapsed = time.time() - t0

        masked = res["masked"]
        row = {"file": entry["file"], "split": entry["split"], "condition": entry["condition"],
               "n_pii": len(entry["pii"]), "blocked": res["blocked"], "block_reason": res["block_reason"],
               "n_masked": len(masked),
               "n_masked_uncertain": (res["n_masked_uncertain"] if res.get("n_masked_uncertain") is not None
                                      else sum("LOW_CONF" in m["reasons"] for m in masked)),
               "n_false_redactions": 0, "seconds": round(elapsed, 2), "error": error}
        for m in masked:
            if overlap_with_any_pii(m["bbox"], entry["pii"]) < FALSE_REDACTION_OVERLAP \
                    and "LOW_CONF" not in m["reasons"]:
                row["n_false_redactions"] += 1   # masked as PII but no planted PII there
        for it in entry["pii"]:
            surv = None if res["blocked"] else text_survives(it, res["sanitized_text"])
            cov = 1.0 if res["blocked"] else image_coverage(it["bbox"], masked)
            items_out.append({
                "file": entry["file"], "split": entry["split"], "type": it["type"], "text": it["text"],
                "text_survival": surv, "image_coverage": round(cov, 2),
                "text_protected": surv is None,
                "image_protected": cov >= IMAGE_COVER_MIN,
                "protected": res["blocked"] or (surv is None and cov >= IMAGE_COVER_MIN),
                "protected_via": "block" if res["blocked"] else
                                 ("redaction" if (surv is None and cov >= IMAGE_COVER_MIN) else None),
            })
        rows.append(row)

    summary = summarize(rows, items_out)
    summary["config"] = {"pipeline": args.pipeline, "detector": args.detector, "split": args.split,
                         "image_cover_min": IMAGE_COVER_MIN,
                         "min_seg": CONFIG.get("min_seg"), "min_mean": CONFIG.get("min_mean")}
    RESULTS.mkdir(exist_ok=True)
    tag = f"{args.pipeline}_{args.detector}_{args.split}"
    if CONFIG.get("min_seg") is not None:
        tag += f"_seg{CONFIG['min_seg']}"
    for key, short in (("low_conf_mode", "mode"), ("max_low_conf_count_fraction", "cnt"),
                       ("max_low_conf_area_fraction", "area"), ("block_on_risky_low_conf", "risky")):
        if CONFIG.get(key) is not None:
            tag += f"_{short}{CONFIG[key]}"
    (RESULTS / f"{tag}.json").write_text(json.dumps({"summary": summary, "screenshots": rows,
                                                      "pii_items": items_out}, indent=2))
    (RESULTS / f"{tag}.md").write_text(render_markdown(summary, rows, items_out))
    print(render_markdown(summary, rows, items_out))
    print(f"\nSaved: results/{tag}.json and results/{tag}.md")


def pct(a, b):
    return round(100 * a / b, 1) if b else None


def summarize(rows, items):
    clean = [r for r in rows if r["n_pii"] == 0]
    by_type = {}
    for t in sorted({i["type"] for i in items}):
        sub = [i for i in items if i["type"] == t]
        by_type[t] = {"n": len(sub), "protected_pct": pct(sum(i["protected"] for i in sub), len(sub)),
                      "text_protected_pct": pct(sum(i["text_protected"] for i in sub), len(sub)),
                      "image_protected_pct": pct(sum(i["image_protected"] for i in sub), len(sub))}
    return {
        "screenshots": len(rows),
        "block_rate_pct": pct(sum(r["blocked"] for r in rows), len(rows)),
        "block_rate_on_clean_pages_pct": pct(sum(r["blocked"] for r in clean), len(clean)),
        "pii_items": len(items),
        "pii_protected_pct": pct(sum(i["protected"] for i in items), len(items)),
        "pii_protected_by_redaction_pct": pct(sum(i["protected_via"] == "redaction" for i in items), len(items)),
        "pii_protected_only_by_blocking_pct": pct(sum(i["protected_via"] == "block" for i in items), len(items)),
        "pages_released": sum(not r["blocked"] for r in rows),
        "block_reasons": dict(__import__("collections").Counter(
            (r["block_reason"] or "").split(":")[0] for r in rows if r["blocked"])),
        "pii_text_protected_pct": pct(sum(i["text_protected"] for i in items), len(items)),
        "pii_image_protected_pct": pct(sum(i["image_protected"] for i in items), len(items)),
        "surviving_in_text": sum(i["text_survival"] is not None for i in items),
        "surviving_in_image": sum(not i["image_protected"] for i in items),
        "masked_uncertain_segments": sum(r["n_masked_uncertain"] for r in rows),
        "false_pii_redactions": sum(r["n_false_redactions"] for r in rows),
        "errors": sum(1 for r in rows if r["error"]),
        "by_type": by_type,
    }


def render_markdown(s, rows, items):
    c = s["config"]
    out = [f"# Evaluation: pipeline={c['pipeline']}, detector={c['detector']}, split={c['split']}\n",
           "| Metric | Value |", "|---|---|"]
    for k in ("screenshots", "pages_released", "block_rate_pct", "block_rate_on_clean_pages_pct", "block_reasons",
              "pii_items", "pii_protected_by_redaction_pct", "pii_protected_only_by_blocking_pct",
              "pii_protected_pct", "pii_text_protected_pct", "pii_image_protected_pct",
              "surviving_in_text", "surviving_in_image", "masked_uncertain_segments",
              "false_pii_redactions", "errors"):
        out.append(f"| {k} | {s[k]} |")
    out += ["\n## By PII type", "| Type | n | protected % | text % | image % |", "|---|---|---|---|---|"]
    for t, v in s["by_type"].items():
        out.append(f"| {t} | {v['n']} | {v['protected_pct']} | {v['text_protected_pct']} | {v['image_protected_pct']} |")
    leaks = [i for i in items if not i["protected"]]
    out.append(f"\n## Unprotected items ({len(leaks)})")
    for i in leaks:
        out.append(f"- {i['file']} [{i['type']}] text-survival={i['text_survival']} "
                   f"image-coverage={i['image_coverage']}")
    out.append("\n_Note: 'protected' means not recoverable from the outgoing text AND >=90% of the "
               "planted box covered in the image, or the page was blocked. A pass here means no planted "
               "PII leaked in this set; it is not a proof for unseen screenshots._")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", choices=["real", "selftest"], default="real")
    ap.add_argument("--detector", choices=list(DETECTORS), default="regex")
    ap.add_argument("--split", choices=["all", "dev", "test"], default="all")
    ap.add_argument("--pipeline-import", default="ml.pii_detector.ocr.ocr_pipeline:OCRPipeline",
                    help="module:Class of your OCRPipeline (the file that defines process_verified)")
    ap.add_argument("--project-root", default=str(HERE.parents[3]),
                    help="folder that contains the 'ocr' package")
    ap.add_argument("--min-seg", type=float, default=None, help="segment confidence threshold (default: pipeline's 0.60)")
    ap.add_argument("--min-mean", type=float, default=None, help="page mean confidence threshold (default: 0.50)")
    ap.add_argument("--low-conf-mode", choices=["mask", "block"], default=None,
                    help="'block' reproduces the old behaviour (any low segment blocks the page)")
    ap.add_argument("--max-low-count", type=float, default=None, help="e.g. 0.30")
    ap.add_argument("--max-low-area", type=float, default=None, help="e.g. 0.30")
    ap.add_argument("--risky-block", choices=["on", "off"], default=None,
                    help="block when an uncertain segment contains digits or '@' (default on)")
    ap.add_argument("--cache-tag", default="v1",
                    help="cache EasyOCR output under results/ocr_cache/<tag>; '' disables. Bump when OCR settings change")
    a = ap.parse_args()
    CONFIG.update(pipeline_import=a.pipeline_import, project_root=a.project_root, min_seg=a.min_seg,
                  min_mean=a.min_mean, cache_tag=a.cache_tag, detector_name=a.detector,
                  low_conf_mode=a.low_conf_mode, max_low_conf_count_fraction=a.max_low_count,
                  max_low_conf_area_fraction=a.max_low_area,
                  block_on_risky_low_conf=None if a.risky_block is None else a.risky_block == "on")
    evaluate(a)
