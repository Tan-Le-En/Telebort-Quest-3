"""
====================================================================
YOLOv8 Hand Gesture Model — 10-Photo Investigation Harness
====================================================================
Test the trained Rock-Paper-Scissors model (content/weights/best.pt)
on 10 of your own photos under different conditions, then auto-write
the Investigation Note section as investigation_report.md.

The 10 conditions:
  1. bright light            6. multiple hands
  2. dim light               7. partial occlusion
  3. plain background        8. unusual angle
  4. cluttered background    9. gloved / covered hand
  5. fast motion            10. distractor (no hand — FP check)

Usage (run from this folder):
  python evaluate_hand_photos.py --all        # capture -> analyze -> report
  python evaluate_hand_photos.py --capture    # take the 10 photos only
  python evaluate_hand_photos.py --analyze    # run the model on test_photos/
  python evaluate_hand_photos.py --report     # regenerate report from last run
  python evaluate_hand_photos.py              # interactive menu

Outputs:
  test_photos/            your 10 raw photos (01_bright_light.jpg, ...)
  test_results/           annotated result images + summary.json
  investigation_report.md the Investigation Note section (final deliverable)
====================================================================
"""

import os
import sys
import json
import argparse
from datetime import datetime

import cv2 as cv
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    print("❌ ultralytics is not installed. Run: pip install ultralytics")
    sys.exit(1)

# ------------------------------------------------------------------
# Paths & settings
# ------------------------------------------------------------------
MODEL_PATH = "content/weights/best.pt"
TEST_DIR = "test_photos"
RESULTS_DIR = "test_results"
REPORT_FILE = "investigation_report.md"
DEFAULT_CONF = 0.25

IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp")

# ------------------------------------------------------------------
# The 10 test conditions
#   expect_min_detections: how many hands the photo must contain
#   expect_zero:           True for the distractor (a detection = FP)
# ------------------------------------------------------------------
CONDITIONS = [
    {
        "id": 1, "name": "01_bright_light", "title": "Bright Light",
        "instructions": "Bright lamp or daylight window directly on your hand. Make a gesture.",
        "stressor": "Direct bright illumination, minimal shadows",
        "expect_min_detections": 1, "expect_zero": False,
    },
    {
        "id": 2, "name": "02_dim_light", "title": "Dim Light",
        "instructions": "Lights off / dim lamp. Same gesture, underexposed scene.",
        "stressor": "Low light, sensor noise, low contrast",
        "expect_min_detections": 1, "expect_zero": False,
    },
    {
        "id": 3, "name": "03_plain_background", "title": "Plain Background",
        "instructions": "Hand in front of a plain wall or clean desk. Any gesture.",
        "stressor": "Zero distractors (baseline)",
        "expect_min_detections": 1, "expect_zero": False,
    },
    {
        "id": 4, "name": "04_cluttered_background", "title": "Cluttered Background",
        "instructions": "Hand in front of books, monitor, patterned fabric — busy scene.",
        "stressor": "Background edges / textures that can trigger phantom detections",
        "expect_min_detections": 1, "expect_zero": False,
    },
    {
        "id": 5, "name": "05_fast_motion", "title": "Fast Motion",
        "instructions": "Wave / snap your hand fast and press SPACE mid-motion for blur.",
        "stressor": "Motion blur smears finger edges",
        "expect_min_detections": 1, "expect_zero": False,
    },
    {
        "id": 6, "name": "06_multiple_hands", "title": "Multiple Hands",
        "instructions": "Two hands in frame at once, e.g. rock vs scissors.",
        "stressor": "Multi-instance detection + NMS behaviour",
        "expect_min_detections": 2, "expect_zero": False,
    },
    {
        "id": 7, "name": "07_partial_occlusion", "title": "Partial Occlusion",
        "instructions": "Cover ~half the hand with a book / sleeve / desk edge.",
        "stressor": "30-50% of the hand hidden",
        "expect_min_detections": 1, "expect_zero": False,
    },
    {
        "id": 8, "name": "08_unusual_angle", "title": "Unusual Angle",
        "instructions": "Steep tilt, edge-on view, or top-down shot of the hand.",
        "stressor": "Non-canonical perspective, foreshortened fingers",
        "expect_min_detections": 1, "expect_zero": False,
    },
    {
        "id": 9, "name": "09_glove", "title": "Gloved Hand",
        "instructions": "Winter glove / dish glove / sleeve pulled over the fingers.",
        "stressor": "No skin tone or skin texture",
        "expect_min_detections": 1, "expect_zero": False,
    },
    {
        "id": 10, "name": "10_distractor", "title": "Distractor (no hand)",
        "instructions": "Show a non-hand object: mug, stuffed toy, folded sock.",
        "stressor": "Negative sample — tests false positives",
        "expect_min_detections": 0, "expect_zero": True,
    },
]

# Conditions that map to the "Where YOLO fails" failure modes,
# in the order the report discusses them.
FAILURE_MODES = [
    {"conditions": [5],  "mode": "Motion blur",
     "why": "blur smears the finger edges and joint contours the CNN keys on"},
    {"conditions": [7],  "mode": "Partial occlusion",
     "why": "with palm or knuckles hidden, the model loses the silhouette it needs"},
    {"conditions": [9],  "mode": "Gloves / covered hands",
     "why": "fabric removes skin tone, nails and creases — if training data was bare hands, features stop firing"},
    {"conditions": [8],  "mode": "Unusual angles",
     "why": "steep perspectives foreshorten fingers; box aspect ratios drift far from training poses"},
    {"conditions": [4, 10], "mode": "Clutter / false positives",
     "why": "rounded, skin-toned or textured objects can trigger phantom detections"},
    {"conditions": [2],  "mode": "Dim light",
     "why": "underexposure drowns the contrast between fingers and background"},
]


# ==================================================================
# Capture
# ==================================================================
def setup_dirs():
    os.makedirs(TEST_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)


def photo_path_for(cond):
    return os.path.join(TEST_DIR, f"{cond['name']}.jpg")


def open_webcam():
    """Open the camera; index 1 first (common for USB cams on Windows), then 0."""
    cap = cv.VideoCapture(1, cv.CAP_DSHOW if sys.platform.startswith("win") else cv.CAP_ANY)
    if not cap.isOpened():
        cap = cv.VideoCapture(0)
    return cap


def all_photos_present():
    return all(os.path.exists(photo_path_for(c)) for c in CONDITIONS)


def interactive_capture():
    """Guided capture of the 10 condition photos. Returns True if all 10 exist after."""
    setup_dirs()
    total = len(CONDITIONS)

    print("=" * 62)
    print("📸 10-PHOTO GUIDED CAPTURE")
    print("=" * 62)
    print("Controls:  [SPACE] capture / retake   [S] keep existing & skip   [Q] quit")

    cap = open_webcam()
    if not cap.isOpened():
        print("❌ Could not open a webcam. Drop your photos into test_photos/ instead")
        print("   (named 01_bright_light.jpg ... 10_distractor.jpg) and run --analyze.")
        return False

    cv.namedWindow("10-Photo Hand Investigation", cv.WINDOW_NORMAL)

    for idx, cond in enumerate(CONDITIONS):
        path = photo_path_for(cond)
        has_existing = os.path.exists(path)

        while True:
            ok, frame = cap.read()
            if not ok:
                print("❌ Failed to read a frame from the webcam.")
                cap.release()
                cv.destroyAllWindows()
                return False

            display = cv.flip(frame, 1)          # mirror for natural preview
            clean = display.copy()               # frame WITHOUT overlays — this gets saved
            h, w = display.shape[:2]

            # -- UI overlay (display only, never saved) --
            banner = display.copy()
            cv.rectangle(banner, (0, 0), (w, 96), (20, 20, 20), -1)
            cv.addWeighted(banner, 0.75, display, 0.25, 0, display)

            cv.putText(display, f"[{idx + 1}/{total}] {cond['title']}", (16, 34),
                       cv.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
            cv.putText(display, cond["instructions"], (16, 64),
                       cv.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1)
            hint = ("[SPACE] retake   [S] keep existing   [Q] quit"
                    if has_existing else "[SPACE] capture   [R] another angle   [Q] quit")
            cv.putText(display, hint, (16, 86),
                       cv.FONT_HERSHEY_SIMPLEX, 0.52, (150, 255, 150), 1)

            # guide box
            bw, bh = int(w * 0.45), int(h * 0.6)
            x1, y1 = (w - bw) // 2, (h - bh) // 2 + 40
            cv.rectangle(display, (x1, y1), (x1 + bw, y1 + bh), (0, 200, 255), 2)
            cv.putText(display, "hand here", (x1 + 8, y1 - 8),
                       cv.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)

            cv.imshow("10-Photo Hand Investigation", display)
            key = cv.waitKey(20) & 0xFF

            if key in (27, ord("q")):
                cap.release()
                cv.destroyAllWindows()
                remaining = total - idx
                print(f"\n⚠️  Capture stopped early — {remaining} condition(s) left.")
                return all_photos_present()

            if key == ord("s") and has_existing:
                print(f"⏭️  Kept existing {cond['name']}.jpg")
                break

            if key in (32, ord("r")):            # SPACE or R = (re)capture
                # webcams buffer frames — grab a few so we save what you're seeing now
                for _ in range(6):
                    ok, fresh = cap.read()
                    if ok:
                        clean = cv.flip(fresh, 1)
                cv.imwrite(path, clean)
                has_existing = True
                print(f"✅ Saved {idx + 1}/{total}: {path}")

                flash = clean.copy()
                cv.rectangle(flash, (0, 0), (w, h), (0, 255, 0), -1)
                cv.addWeighted(flash, 0.35, clean, 0.65, 0, flash)
                cv.putText(flash, "SAVED", (w // 2 - 110, h // 2),
                           cv.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4)
                cv.imshow("10-Photo Hand Investigation", flash)
                cv.waitKey(450)
                break

    cap.release()
    cv.destroyAllWindows()
    print(f"\n🎉 All 10 photos captured in {TEST_DIR}/")
    return True


# ==================================================================
# Analysis
# ==================================================================
def find_photo(cond):
    """Exact condition filename first; fallback to the Nth image in test_photos/."""
    for ext in (".jpg", ".jpeg", ".png", ".webp", ".JPG", ".JPEG", ".PNG", ".WEBP"):
        p = os.path.join(TEST_DIR, cond["name"] + ext)
        if os.path.exists(p):
            return p
    if os.path.isdir(TEST_DIR):
        imgs = sorted(f for f in os.listdir(TEST_DIR) if f.lower().endswith(IMG_EXTS))
        if len(imgs) >= cond["id"]:
            return os.path.join(TEST_DIR, imgs[cond["id"] - 1])
    return None


def _class_names(classes):
    """Normalize ultralytics model.names (dict {0:'rock',...}) or JSON-loaded
    {"0":"rock",...} / list forms into an ordered list of class name strings."""
    if isinstance(classes, dict):
        return [str(v) for _, v in sorted(classes.items(), key=lambda kv: int(kv[0]))]
    return [str(c) for c in (classes or [])]


def verdict_for(cond, detections):
    """Return (verdict, false_positive_note) from expectations vs detections."""
    n = len(detections)

    if cond["expect_zero"]:
        if n == 0:
            return "PASS", "None — distractor correctly rejected"
        best = max(detections, key=lambda d: d["confidence"])
        return "FAIL", (f"YES — {best['class']} at {best['confidence']:.2f} "
                        f"({n} detection(s) on a non-hand object)")

    if n >= cond["expect_min_detections"]:
        fp = "None"
        if n > cond["expect_min_detections"]:
            extra = n - cond["expect_min_detections"]
            fp = f"{extra} extra box(es) — possible double-detection / background FP"
        return "PASS", fp

    if n > 0:
        return "PARTIAL", (f"Expected {cond['expect_min_detections']} hand(s), got {n} — "
                           "under-detection")
    return "FAIL", "No detection (false negative)"


def run_evaluation(conf_threshold=DEFAULT_CONF):
    """Run the model on every condition photo; return results + write summary.json."""
    setup_dirs()

    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model not found at '{MODEL_PATH}'.")
        return None

    print("\n" + "=" * 62)
    print(f"🔍 Loading model: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    class_names = model.names
    print(f"✅ Model classes: {class_names}  |  conf threshold: {conf_threshold}")

    results_data = []
    print("\n📊 Running inference on the 10 photos...\n")

    for cond in CONDITIONS:
        src = find_photo(cond)
        row = {
            "id": cond["id"], "name": cond["name"], "title": cond["title"],
            "stressor": cond["stressor"],
            "expect_min_detections": cond["expect_min_detections"],
            "expect_zero": cond["expect_zero"],
            "source_path": src,
            "annotated_path": None,
            "status": "COMPLETED",
            "detections": [],
            "primary_result": "No photo",
            "max_confidence": 0.0,
            "num_detections": 0,
            "verdict": "MISSING",
            "false_positive": "N/A",
        }

        if not src:
            print(f"  ⚠️ [{cond['id']}/10] {cond['title']:<24} — photo missing")
            row["status"] = "MISSING_PHOTO"
            row["primary_result"] = "No photo found"
            results_data.append(row)
            continue

        img = cv.imread(src)
        if img is None:
            print(f"  ⚠️ [{cond['id']}/10] {cond['title']:<24} — unreadable image file")
            row["status"] = "UNREADABLE"
            row["primary_result"] = "Image could not be read"
            results_data.append(row)
            continue

        annotated = img.copy()
        results = model(img, conf=conf_threshold, verbose=False)

        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls_name = class_names[int(box.cls[0])]
                conf = float(box.conf[0])
                row["detections"].append(
                    {"class": cls_name, "confidence": round(conf, 3), "box": [x1, y1, x2, y2]})
                cv.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv.putText(annotated, f"{cls_name} {conf:.2f}", (x1, max(y1 - 10, 22)),
                           cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        row["num_detections"] = len(row["detections"])
        verdict, fp_note = verdict_for(cond, row["detections"])
        row["verdict"] = verdict
        row["false_positive"] = fp_note

        if row["detections"]:
            best = max(row["detections"], key=lambda d: d["confidence"])
            row["max_confidence"] = best["confidence"]
            row["primary_result"] = f"{best['class']} ({best['confidence']:.2f})"
        elif cond["expect_zero"]:
            row["primary_result"] = "No detection (correct rejection)"
        else:
            row["primary_result"] = "No detection (false negative)"

        annotated_path = os.path.join(RESULTS_DIR, f"{cond['name']}_result.jpg")
        cv.imwrite(annotated_path, annotated)
        row["annotated_path"] = annotated_path

        results_data.append(row)

        icon = {"PASS": "✅", "PARTIAL": "🟡", "FAIL": "❌"}[verdict]
        print(f"  {icon} [{cond['id']}/10] {cond['title']:<24} {verdict:<8} "
              f"{row['primary_result']:<28} dets={row['num_detections']}")

    results_data.sort(key=lambda r: r["id"])

    meta = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "model_path": MODEL_PATH,
        "model_classes": class_names,
        "conf_threshold": conf_threshold,
    }
    with open(os.path.join(RESULTS_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "results": results_data}, f, indent=2)

    for r in results_data:
        r["model_classes"] = class_names

    print(f"\n💾 summary.json -> {RESULTS_DIR}/")
    return results_data


# ==================================================================
# Report generation (fully data-driven)
# ==================================================================
def _stats(results, conf_threshold):
    should_detect = [r for r in results if not r["expect_zero"]
                     and r["status"] == "COMPLETED"]
    detected = [r for r in should_detect if r["num_detections"] > 0]
    pos_confs = [r["max_confidence"] for r in results
                 if r["status"] == "COMPLETED" and r["num_detections"] > 0]
    distractor = next((r for r in results if r["expect_zero"]), None)
    fp_count = sum(1 for r in results
                   if r["status"] == "COMPLETED"
                   and (r["expect_zero"] and r["num_detections"] > 0
                        or not r["expect_zero"] and r["false_positive"] != "None"
                        and r["verdict"] == "PASS"))
    return {
        "conf": conf_threshold,
        "completed": sum(1 for r in results if r["status"] == "COMPLETED"),
        "pass": sum(1 for r in results if r.get("verdict") == "PASS"),
        "partial": sum(1 for r in results if r.get("verdict") == "PARTIAL"),
        "fail": sum(1 for r in results if r.get("verdict") == "FAIL"),
        "detect_rate": (f"{len(detected)}/{len(should_detect)}"
                        if should_detect else "n/a"),
        "mean_conf": float(np.mean(pos_confs)) if pos_confs else 0.0,
        "baseline_conf": max((r["max_confidence"] for r in results
                              if r["id"] in (1, 3) and r["num_detections"] > 0),
                             default=None),
        "fp_count": fp_count,
        "distractor_clean": bool(distractor and distractor["status"] == "COMPLETED"
                                 and distractor["num_detections"] == 0),
    }


def _finding_sentence(r, stats):
    """One data-grounded sentence describing what happened for this photo."""
    if r["status"] == "MISSING_PHOTO":
        return "Photo was not captured, so this condition was not tested."
    if r["status"] == "UNREADABLE":
        return "Photo file could not be opened, so this condition was not tested."

    n, v = r["num_detections"], r["verdict"]
    if r["expect_zero"]:
        if n == 0:
            return ("No detection at all — the model correctly rejected the non-hand "
                    "object, so false positives are not a problem in this scene.")
        dets = ", ".join(f"{d['class']} {d['confidence']:.2f}" for d in r["detections"])
        return (f"The distractor triggered {n} false detection(s): {dets} — "
                "the model fires on non-hand objects in this scene.")
    if v == "PASS" and n == r["expect_min_detections"]:
        conf = r["max_confidence"]
        base = stats["baseline_conf"]
        vs = (f" (baseline photo scored {base:.2f}, delta {conf - base:+.2f})"
              if base is not None and r["id"] not in (1, 3) else "")
        return (f"Detected cleanly with {n} box(es); top confidence {conf:.2f}{vs}.")
    if v == "PASS":
        return (f"Detected {n} box(es) where {r['expect_min_detections']} was "
                f"expected (top confidence {r['max_confidence']:.2f}) — usable, "
                "but watch the extra boxes.")
    if v == "PARTIAL":
        return (f"Only {n} of the expected {r['expect_min_detections']} hand(s) "
                f"detected (top confidence {r['max_confidence']:.2f}) — detection "
                "degrades but does not collapse here.")
    return (f"No detection above the {stats['conf']:.2f} confidence threshold — "
            "the model failed completely under this condition.")


def generate_report(results_data, conf_threshold=DEFAULT_CONF):
    """Write the Investigation Note section from the actual run data."""
    if not results_data:
        print("❌ No evaluation data — run --analyze first.")
        return None

    s = _stats(results_data, conf_threshold)

    rep = []
    rep.append("## Investigation\n")
    rep.append("**Test the trained model with 10 of my own hand photos under "
               "different conditions.**\n")
    classes = _class_names(results_data[0].get("model_classes")) \
        if results_data else []
    rep.append(f"- **Model:** `{MODEL_PATH}` — classes: {', '.join(classes)}"
               if classes else f"- **Model:** `{MODEL_PATH}`")
    rep.append(f"- **Evaluated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    rep.append(f"- **Confidence threshold:** {conf_threshold}")
    rep.append(f"- **Verdicts:** {s['pass']} PASS · {s['partial']} PARTIAL · "
               f"{s['fail']} FAIL (of {s['completed']} photos taken)\n")
    rep.append("---\n")

    # ---------------- 1. What you tested ----------------
    rep.append("### What I tested\n")
    rep.append("10 photos taken with my own webcam, one per condition, covering "
               "lighting, background, motion, scene complexity, occlusion, angle, "
               "gloves and a no-hand distractor:\n")
    rep.append("| # | Condition | What it stresses | Photo |")
    rep.append("|---|-----------|------------------|-------|")
    for r in results_data:
        got = "✅" if r["status"] == "COMPLETED" else "⚠️ missing"
        rep.append(f"| {r['id']} | **{r['title']}** | {r['stressor']} | {got} |")
    rep.append("")

    # ---------------- 2. What you found ----------------
    rep.append("### What I found\n")
    rep.append(f"**Summary:** detection rate on the 9 must-detect conditions: "
               f"**{s['detect_rate']}** · mean confidence on positive detections: "
               f"**{s['mean_conf']:.2f}** · false-positive conditions: "
               f"**{s['fp_count']}** · distractor cleanly rejected: "
               f"**{'yes' if s['distractor_clean'] else 'no'}**.\n")
    rep.append("Per photo (detection result, confidence, false positives):\n")
    rep.append("| # | Condition | Result | Conf | Verdict | False positives |")
    rep.append("|---|-----------|--------|:----:|:-------:|-----------------|")
    for r in results_data:
        if r["status"] != "COMPLETED":
            rep.append(f"| {r['id']} | {r['title']} | — | — | ⚠️ not tested | — |")
            continue
        icon = {"PASS": "✅ PASS", "PARTIAL": "🟡 PARTIAL", "FAIL": "❌ FAIL"}[r["verdict"]]
        conf = f"{r['max_confidence']:.2f}" if r["num_detections"] else "0.00"
        rep.append(f"| {r['id']} | {r['title']} | `{r['primary_result']}` | {conf} "
                   f"| {icon} | {r['false_positive']} |")
    rep.append("")
    rep.append("Findings, photo by photo:\n")
    for r in results_data:
        rep.append(f"- **{r['id']:02d} · {r['title']}** — {_finding_sentence(r, s)}")
    rep.append("")
    rep.append("Annotated outputs (boxes as drawn by the model):\n")
    linked = [r for r in results_data if r.get("annotated_path")]
    for r in linked:
        rep.append(f"![{r['name']}]({r['annotated_path'].replace(os.sep, '/')})")
    if linked:
        rep.append("")
    rep.append("---\n")

    # ---------------- 3. Where YOLO fails ----------------
    rep.append("### Where YOLO fails\n")
    rep.append(f"Failure modes observed in *this* run (everything below is from the "
               f"10 photos above, at conf ≥ {conf_threshold:.2f}):\n")
    any_failure = False
    for fm in FAILURE_MODES:
        rows = [r for r in results_data if r["id"] in fm["conditions"]]
        bad = [r for r in rows if r.get("verdict") in ("FAIL", "PARTIAL")]
        fp = [r for r in rows if r not in bad and r.get("expect_zero")
              and r.get("num_detections", 0) > 0]
        extra = [r for r in rows if r not in bad and r not in fp
                 and r.get("status") == "COMPLETED" and not r.get("expect_zero")
                 and r.get("verdict") == "PASS"
                 and r.get("false_positive") not in (None, "None", "N/A")]
        problems = bad + fp + extra
        if problems:
            any_failure = True
            parts = []
            for r in problems:
                n = r["num_detections"]
                if r["expect_zero"]:
                    parts.append(f"condition {r['id']:02d} fired on a non-hand object "
                                 f"(best: {r['primary_result']})")
                elif r in extra:
                    parts.append(f"condition {r['id']:02d} ({r['title']}) produced "
                                 f"{n - r['expect_min_detections']} phantom box(es) "
                                 "on the background")
                elif n == 0:
                    parts.append(f"condition {r['id']:02d} ({r['title']}) produced "
                                 "no detection at all")
                else:
                    parts.append(f"condition {r['id']:02d} ({r['title']}) dropped to "
                                 f"conf {r['max_confidence']:.2f} / "
                                 f"{n} of {r['expect_min_detections']} hands found")
            rep.append(f"- **{fm['mode']} — failed here.** {'; '.join(parts)}. "
                       f"Why: {fm['why']}.")
        else:
            held = []
            for r in rows:
                if r["status"] != "COMPLETED":
                    continue
                if r["expect_zero"]:
                    held.append(f"{r['id']:02d} {r['title']} (correctly rejected)")
                else:
                    held.append(f"{r['id']:02d} {r['title']} (conf {r['max_confidence']:.2f})")
            if held:
                rep.append(f"- **{fm['mode']} — held up in this test.** {', '.join(held)}. "
                           f"The risk was: {fm['why']}. One passing photo is not "
                           "proof for all scenes.")
            else:
                rep.append(f"- **{fm['mode']} — not testable.** "
                           "Photo missing for this condition.")
    if not any_failure:
        if s["completed"] > 0 and s["pass"] == s["completed"] and s["completed"] == 10:
            rep.append("\nNo failure mode triggered in this batch — the model survived "
                       "all 10 conditions. That is a sign of a good webcam setup, not "
                       "robustness: training conditions here are still close to the "
                       "deployment conditions.")
        else:
            rep.append(f"\nNo failure mode triggered in the {s['completed']}/10 photos "
                       "tested so far.")
    rep.append("")
    rep.append("---\n")

    # ---------------- 4. What it means in production ----------------
    rep.append("### What it means in production\n")
    rep.append("If this model shipped today as the core mechanic of an RPS game for "
               "kids, the first 100 users would hit these complaints — ordered by how "
               "badly each failure mode showed up in *my* test:\n")

    complaints_by_mode = {
        5: ("\"It never saw my move!\" — kids throw the gesture fast on *shoot!*, and "
            "my fast-motion photo shows what happens: the blur kills detection right "
            "at the moment that matters. Every kid would hit this within minutes.",
            3),
        6: ("\"My brother broke the game!\" — the model boxes every hand in frame with "
            "no identity tracking; a sibling walking past changes whose move gets "
            "counted.", 2),
        2: ("\"It doesn't work in my bedroom at night\" — kids play in dim rooms and "
            "backlit against windows; low light tanks confidence exactly like my "
            "dim-light photo.", 2),
        9: ("\"It won't work with my gloves on\" — winter mornings and cold classrooms "
            "mean gloves; if the model leans on skin-tone features, it stops working "
            "seasonally.", 2),
        7: ("\"It missed my hand when my sleeve covered it\" — oversized hoodies "
            "occlude half the hand constantly in real use.", 1),
        8: ("\"It only works if I sit perfectly straight\" — laptop-below-face webcam "
            "angles and leaning-in kids produce exactly the off-axis views that "
            "degrade detection.", 1),
        10: ("\"It said ROCK at my sandwich\" — phantom detections on everyday objects "
             "make the game feel random and unfair.", 3),
        4: ("\"It hallucinated hands out of my messy room\" — cluttered backgrounds "
            "produce low-confidence ghost boxes.", 1),
    }

    fired = set()
    entries = []
    for fm in FAILURE_MODES:
        rows = [r for r in results_data if r["id"] in fm["conditions"]]
        bad = [r for r in rows if r.get("verdict") in ("FAIL", "PARTIAL")]
        fp = [r for r in rows if r not in bad and r.get("expect_zero")
              and r.get("num_detections", 0) > 0]
        problems = bad + fp
        if not problems:
            continue
        worst = max({"FAIL": 2, "PARTIAL": 1}.get(r.get("verdict"), 0) for r in problems)
        fired.add(fm["mode"])
        for cid in fm["conditions"]:
            if cid in complaints_by_mode:
                text, boost = complaints_by_mode[cid]
                entries.append((worst + boost, text))

    if entries:
        entries.sort(key=lambda t: -t[0])
        seen = set()
        count = 0
        for _, text in entries:
            key = text[:40]
            if key not in seen:
                seen.add(key)
                count += 1
                rep.append(f"{count}. {text}")
        rep.append("")
    else:
        rep.append("No failure mode fired in this test batch, so the loudest early "
                   "complaints would likely come from *scale* instead: kid hands "
                   "(smaller, chubbier than the adult hands this dataset was built "
                   "from), phones held at arm's length making hands tiny in frame, "
                   "and screens with auto-exposure that flicker between my bright and "
                   "dim conditions several times a session.\n")

    rep.append("**What I'd ship with on day one (mitigations):**\n")
    rep.append("- **Stability window:** require the same gesture for 3-5 consecutive "
               "frames before counting a move — this alone neutralizes the motion-blur "
               "complaint, since kids pause for a beat after throwing.")
    rep.append("- **One-player lock:** track the largest / most central hand and ignore "
               "everything else, so siblings in the background can't corrupt the move.")
    rep.append("- **Low-light fallback:** CLAHE (or just raising `imgsz`) before "
               "inference in dark frames, plus an on-screen \"too dark — find a lamp\" "
               "prompt instead of silently failing.")
    rep.append("- **Guided UI:** a circle that lights up when a hand is detected with "
               "confidence > 0.5, so kids get feedback before the game starts.")
    rep.append("- **Data fixes next:** collect ~200 images of gloved, occluded and "
               "blurry hands (the exact conditions I photographed) and fine-tune — "
               "these are cheap to collect and directly patch the observed failures.")
    rep.append("")

    report_text = "\n".join(rep)
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(f"\n📄 Investigation report written -> {REPORT_FILE}")
    return REPORT_FILE


# ==================================================================
# Entry point
# ==================================================================
def load_prev_results():
    path = os.path.join(RESULTS_DIR, "summary.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    results = payload["results"]
    # re-attach model class names for the report header
    classes = payload.get("meta", {}).get("model_classes", [])
    for r in results:
        r["model_classes"] = classes
    return results, payload.get("meta", {}).get("conf_threshold", DEFAULT_CONF)


def main():
    ap = argparse.ArgumentParser(description="YOLOv8 10-photo investigation harness")
    ap.add_argument("--all", action="store_true",
                    help="capture -> analyze -> report in one go")
    ap.add_argument("--capture", action="store_true",
                    help="take the 10 photos with the webcam")
    ap.add_argument("--analyze", action="store_true",
                    help="run the model on photos in test_photos/")
    ap.add_argument("--report", action="store_true",
                    help="generate investigation_report.md")
    ap.add_argument("--conf", type=float, default=DEFAULT_CONF,
                    help=f"confidence threshold (default {DEFAULT_CONF})")
    args = ap.parse_args()

    if args.all:
        if not interactive_capture() and not any(
                os.path.exists(photo_path_for(c)) for c in CONDITIONS):
            print("❌ No photos available — nothing to analyze.")
            return
        results = run_evaluation(args.conf)
        generate_report(results, args.conf)
        return

    if not (args.capture or args.analyze or args.report):
        print("=" * 62)
        print("🤖 YOLOv8 10-Photo Investigation Harness")
        print("=" * 62)
        print(" 1. Full pipeline (capture -> analyze -> report)")
        print(" 2. Take the 10 photos")
        print(" 3. Analyze existing photos")
        print(" 4. Regenerate report from last analysis")
        print(" Q. Quit")
        choice = input("\nChoice [1/2/3/4/Q]: ").strip().lower()
        if choice == "1":
            if interactive_capture() or all_photos_present():
                generate_report(run_evaluation(args.conf), args.conf)
        elif choice == "2":
            interactive_capture()
        elif choice == "3":
            generate_report(run_evaluation(args.conf), args.conf)
        elif choice == "4":
            prev = load_prev_results()
            if prev:
                generate_report(prev[0], prev[1])
            else:
                print(f"❌ No previous analysis found — run --analyze first.")
        return

    if args.capture:
        interactive_capture()
    if args.analyze:
        generate_report(run_evaluation(args.conf), args.conf)
    elif args.report:
        prev = load_prev_results()
        if prev:
            generate_report(prev[0], prev[1])
        else:
            print("❌ No previous analysis found — run --analyze first.")


if __name__ == "__main__":
    main()
