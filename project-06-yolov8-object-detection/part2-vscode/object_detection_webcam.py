# ============================================
# Project 06: YOLOv8 Object Detection
# Live Webcam & Image Detection (Streamlit + OpenCV)
# Enhanced with ROI Zoom, Temporal Smoothing & Hand Guide
# ============================================

import os
import sys
import time
from collections import deque
import numpy as np
import cv2 as cv
from PIL import Image

# Check if running inside Streamlit
def is_running_in_streamlit():
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        return False

# Model paths to check
MODEL_PATHS = [
    "content/weights/best.pt",
    "content/runs/detect/train/weights/best.pt",
    "runs/detect/train/weights/best.pt",
    "best.pt"
]

def get_model_path():
    for p in MODEL_PATHS:
        if os.path.exists(p):
            return p
    return "content/weights/best.pt"


# ====================================================================
# STANDALONE OPENCV MODE (when run with: python object_detection_webcam.py)
# ====================================================================
def run_standalone_opencv():
    from ultralytics import YOLO
    print("=" * 50)
    print("🚀 Running YOLOv8 Standalone Webcam Detection")
    print("=" * 50)

    model_path = get_model_path()
    if not os.path.exists(model_path):
        print(f"❌ Error: Model weights not found at {model_path}")
        return

    model = YOLO(model=model_path)
    class_names = model.names
    print(f"✅ Model loaded from: {model_path}")
    print(f"✅ Classes: {class_names}")

    # Use Camera 1 (Physical USB Webcam) with DirectShow on Windows
    cap = cv.VideoCapture(1, cv.CAP_DSHOW if sys.platform.startswith("win") else cv.CAP_ANY)
    if not cap.isOpened():
        cap = cv.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Error: Could not open webcam!")
        return

    print("✅ Webcam started... Press 'Q' to quit")
    while True:
        success, frame = cap.read()
        if not success:
            print("Error: Could not read frame")
            break

        # Mirror frame
        frame = cv.flip(frame, 1)

        # Run YOLO with imgsz=640 and conf=0.20
        results = model(frame, conf=0.20, imgsz=640, verbose=False)
        for result in results:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                class_name = class_names[cls]

                cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{class_name} {conf:.2f}"
                cv.putText(frame, label, (x1, max(y1 - 10, 25)),
                           cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv.imshow('YOLOv8 Live Detection (Press Q to quit)', frame)
        if cv.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv.destroyAllWindows()
    print("✅ Detection stopped. Goodbye!")


# ====================================================================
# STREAMLIT APPLICATION MODE
# ====================================================================
if not is_running_in_streamlit():
    if __name__ == '__main__':
        run_standalone_opencv()
        sys.exit(0)

# If we are here, we are running inside Streamlit!
import streamlit as st
from ultralytics import YOLO

# Helper for cross-version Streamlit image display compatibility (supports Streamlit 1.28)
def show_img(container, image_data, **kwargs):
    kwargs["use_column_width"] = True
    return container.image(image_data, **kwargs)

# Page Setup
st.set_page_config(
    page_title="YOLOv8 Hand Gesture Detection",
    page_icon="🖐️",
    layout="wide"
)

# Colors and Emojis for detected classes
CLASS_INFO = {
    "rock": {"emoji": "✊", "color": (255, 80, 80)},      # Blue/Red
    "paper": {"emoji": "✋", "color": (50, 205, 50)},     # Green
    "scissors": {"emoji": "✌️", "color": (255, 165, 0)},  # Orange
}

# Initialize Session State
if "selected_camera" not in st.session_state:
    st.session_state.selected_camera = 1

# Load Model
@st.cache_resource
def load_yolo_model():
    model_path = get_model_path()
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found. Checked: {MODEL_PATHS}")
    model = YOLO(model=model_path)
    return model, model_path

try:
    model, loaded_path = load_yolo_model()
    class_names = model.names
except Exception as e:
    st.error("❌ Could not load the YOLO model.")
    st.code(str(e))
    st.info("💡 Ensure `best.pt` is inside `content/weights/` or `content/runs/detect/train/weights/`")
    st.stop()


# Helper function to detect on an OpenCV BGR frame
def detect_on_frame(frame, conf_threshold=0.20, iou_threshold=0.45):
    """Run YOLO detection on a BGR OpenCV frame and draw bounding boxes."""
    results = model(frame, conf=conf_threshold, iou=iou_threshold, imgsz=640, verbose=False)
    detections = []
    annotated = frame.copy()

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = class_names[cls_id].lower().strip()

            detections.append({
                "class": class_name,
                "confidence": conf,
                "box": (x1, y1, x2, y2)
            })

            info = CLASS_INFO.get(class_name, {"emoji": "🎯", "color": (0, 255, 0)})
            bgr_color = (int(info["color"][2]), int(info["color"][1]), int(info["color"][0]))

            cv.rectangle(annotated, (x1, y1), (x2, y2), bgr_color, 3)
            label = f"{info['emoji']} {class_name.upper()} {conf:.1%}"

            # Text background badge
            (w, h), _ = cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv.rectangle(annotated, (x1, max(y1 - 30, 0)), (x1 + w + 10, max(y1, 30)), bgr_color, -1)
            cv.putText(
                annotated,
                label,
                (x1 + 5, max(y1 - 8, 22)),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv.LINE_AA
            )

    return annotated, detections


# ============================================
# SIDEBAR CONTROLS
# ============================================
st.sidebar.title("🖐️ Detection Controls")
st.sidebar.caption(f"Model Weights: `{os.path.basename(loaded_path)}`")

st.sidebar.divider()
st.sidebar.subheader("⚙️ Sensitivity & Accuracy")

conf_slider = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.05,
    max_value=0.80,
    value=0.20,
    step=0.05,
    help="Lower values make the camera detect objects more easily. Recommended: 0.15 - 0.25"
)

iou_slider = st.sidebar.slider(
    "IoU (NMS) Threshold",
    min_value=0.10,
    max_value=0.80,
    value=0.45,
    step=0.05,
    help="Non-Maximum Suppression threshold to filter overlapping boxes."
)

st.sidebar.divider()
st.sidebar.subheader("🎯 Image Processing & Framing")

mirror_mode = st.sidebar.checkbox(
    "🪞 Mirror Mode",
    value=True,
    help="Flips the video feed horizontally so your hand movements feel natural."
)

focus_center = st.sidebar.checkbox(
    "🔍 Center Focus Zoom (Enabled by default)",
    value=True,
    help="Automatically crops out surrounding background clutter and zooms 2-3x into the center."
)

show_target_box = st.sidebar.checkbox(
    "🎯 Hand Target Box (Guide overlay)",
    value=True,
    help="Shows a guide box on screen indicating the optimal scale and position for your hand."
)

temporal_smoothing = st.sidebar.checkbox(
    "⏱️ Temporal Smoothing (5-Frame Buffer)",
    value=True,
    help="Filters out frame-to-frame detection flicker using a rolling 5-frame consensus."
)

st.sidebar.divider()
st.sidebar.subheader("📷 Camera Hardware")

camera_labels = {
    1: "📷 Camera 1 (Physical USB Webcam)",
    0: "⬛ Camera 0 (Cast Virtual Camera)"
}

cam_options = [1, 0]
current_idx = cam_options.index(st.session_state.selected_camera) if st.session_state.selected_camera in cam_options else 0

selected_cam = st.sidebar.selectbox(
    "Active Camera Device",
    options=cam_options,
    index=current_idx,
    format_func=lambda x: camera_labels.get(x, f"Camera {x}"),
    help="Camera 1 is your physical USB webcam. Camera 0 is Cast Virtual Camera."
)
st.session_state.selected_camera = int(selected_cam)

# Expandable Tips for Maximum Accuracy
with st.sidebar.expander("💡 4 Tips for Maximum Accuracy"):
    st.markdown("""
    1. **Hand Distance**: Hold your hand about **1.5 ft (45 cm)** from the camera so it fills around 40% of the box.
    2. **Background**: A plain wall or solid background works best. Avoid clutter, faces, or moving people in the background.
    3. **Lighting**: Make sure light is shining on your hand, not behind you (avoid backlighting).
    4. **Orientation**:
       - ✋ **Paper**: Open palm flat, facing the camera.
       - ✊ **Rock**: Fist with knuckles facing forward or to the side.
       - ✌️ **Scissors**: Two clear V-shaped fingers pointing upward.
    """)


# ============================================
# MAIN INTERFACE (TABS)
# ============================================
st.title("🖐️ YOLOv8 Real-Time Gesture Detection")
st.write(f"Classes: **Rock ✊**, **Paper ✋**, **Scissors ✌️** | Active Confidence: **{conf_slider:.0%}**")

tab1, tab2, tab3 = st.tabs([
    "🎥 Live Webcam Detection",
    "📁 Image Upload & Snapshot",
    "🧪 10-Photo Testing & Investigation Report"
])

# --------------------------------------------
# TAB 1: LIVE WEBCAM
# --------------------------------------------
with tab1:
    st.subheader("🎥 Live Webcam Stream")
    st.write("Turn on the toggle below. Place your hand in the center of the frame.")

    col1, col2 = st.columns([1, 4])
    with col1:
        run_camera = st.toggle("▶️ Start Live Webcam", value=False)

    frame_placeholder = st.empty()
    stats_placeholder = st.empty()

    if run_camera:
        backend = cv.CAP_DSHOW if sys.platform.startswith("win") else cv.CAP_ANY
        cap = cv.VideoCapture(st.session_state.selected_camera, backend)
        if not cap.isOpened():
            cap = cv.VideoCapture(st.session_state.selected_camera)

        if not cap.isOpened():
            st.error(
                f"❌ Could not open camera {st.session_state.selected_camera}. "
                "Ensure no other app is using your webcam and the camera index is correct."
            )
        else:
            cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)

            fps_time = time.time()
            frame_count = 0
            fps_display = 0.0

            # Buffer for temporal smoothing (last 5 detections)
            recent_detections = deque(maxlen=5)

            try:
                while run_camera:
                    loop_start = time.time()
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        st.warning("⚠️ Failed to grab frame from camera.")
                        break

                    # 1. 🪞 Mirror Mode
                    if mirror_mode:
                        frame = cv.flip(frame, 1)

                    h, w = frame.shape[:2]

                    # 2. 🔍 Center Focus Zoom (Crops out room clutter & resizes to exact 640x640)
                    if focus_center:
                        crop_size = int(min(h, w) * 0.85)
                        y1 = (h - crop_size) // 2
                        x1 = (w - crop_size) // 2
                        frame = frame[y1:y1 + crop_size, x1:x1 + crop_size]
                        frame = cv.resize(frame, (640, 640), interpolation=cv.INTER_AREA)
                        h, w = frame.shape[:2]

                    # FPS Calculation
                    frame_count += 1
                    if time.time() - fps_time >= 1.0:
                        fps_display = frame_count / (time.time() - fps_time)
                        frame_count = 0
                        fps_time = time.time()

                    # 3. Exact Training Resolution (imgsz=640)
                    annotated_bgr, detections = detect_on_frame(
                        frame,
                        conf_threshold=conf_slider,
                        iou_threshold=iou_slider
                    )

                    # 4. 🎯 Hand Target Box (Guide overlay)
                    if show_target_box:
                        box_w, box_h = int(w * 0.50), int(h * 0.65)
                        bx1 = (w - box_w) // 2
                        by1 = (h - box_h) // 2
                        bx2 = bx1 + box_w
                        by2 = by1 + box_h

                        # Draw stylish corner brackets
                        bracket_len = 25
                        c_color = (0, 240, 200) # Bright cyan-green
                        c_thick = 2
                        # Top-Left
                        cv.line(annotated_bgr, (bx1, by1), (bx1 + bracket_len, by1), c_color, c_thick)
                        cv.line(annotated_bgr, (bx1, by1), (bx1, by1 + bracket_len), c_color, c_thick)
                        # Top-Right
                        cv.line(annotated_bgr, (bx2, by1), (bx2 - bracket_len, by1), c_color, c_thick)
                        cv.line(annotated_bgr, (bx2, by1), (bx2, by1 + bracket_len), c_color, c_thick)
                        # Bottom-Left
                        cv.line(annotated_bgr, (bx1, by2), (bx1 + bracket_len, by2), c_color, c_thick)
                        cv.line(annotated_bgr, (bx1, by2), (bx1, by2 - bracket_len), c_color, c_thick)
                        # Bottom-Right
                        cv.line(annotated_bgr, (bx2, by2), (bx2 - bracket_len, by2), c_color, c_thick)
                        cv.line(annotated_bgr, (bx2, by2), (bx2, by2 - bracket_len), c_color, c_thick)

                        # Subtle guide label
                        cv.putText(
                            annotated_bgr,
                            "Hand Target Area",
                            (bx1 + 10, by1 - 10),
                            cv.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            c_color,
                            1,
                            cv.LINE_AA
                        )

                    # Overlay FPS & Resolution Badge
                    cv.putText(
                        annotated_bgr,
                        f"FPS: {fps_display:.1f} | 640x640 | Conf >= {conf_slider:.0%}",
                        (15, 30),
                        cv.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 255),
                        2,
                        cv.LINE_AA
                    )

                    # Compress frame to JPEG bytes to prevent WebSocket buffer saturation & disconnects
                    success_enc, jpeg_buf = cv.imencode('.jpg', annotated_bgr, [cv.IMWRITE_JPEG_QUALITY, 80])
                    if success_enc:
                        show_img(frame_placeholder, jpeg_buf.tobytes())
                    else:
                        annotated_rgb = cv.cvtColor(annotated_bgr, cv.COLOR_BGR2RGB)
                        show_img(frame_placeholder, annotated_rgb, channels="RGB")

                    # 5. ⏱️ Temporal Smoothing (5-Frame Buffer)
                    if temporal_smoothing:
                        if detections:
                            best_det = max(detections, key=lambda d: d["confidence"])
                            recent_detections.append(best_det["class"])
                        else:
                            recent_detections.append(None)

                        valid_recent = [c for c in recent_detections if c is not None]
                        if valid_recent and (len(valid_recent) >= 2):
                            most_common = max(set(valid_recent), key=valid_recent.count)
                            info = CLASS_INFO.get(most_common, {"emoji": "🎯"})
                            best_conf = max([d["confidence"] for d in detections if d["class"] == most_common], default=conf_slider)
                            stats_placeholder.success(f"### Detected: {info['emoji']} **{most_common.upper()}** (Confidence: {best_conf:.1%})")
                        else:
                            stats_placeholder.info(f"Looking for hand gestures... (Hold hand inside target box)")
                    else:
                        if detections:
                            best_det = max(detections, key=lambda d: d["confidence"])
                            info = CLASS_INFO.get(best_det["class"], {"emoji": "🎯"})
                            stats_placeholder.success(f"### Detected: {info['emoji']} **{best_det['class'].upper()}** ({best_det['confidence']:.1%})")
                        else:
                            stats_placeholder.info("Looking for hand gestures...")

                    # Rate-limiting: sleep enough so Tornado WebSocket heartbeats are never starved
                    loop_time = time.time() - loop_start
                    time.sleep(max(0.04, 0.08 - loop_time))

            finally:
                cap.release()
                frame_placeholder.empty()
                stats_placeholder.info("⏹️ Camera stopped.")
    else:
        frame_placeholder.info("💡 Toggle **'Start Live Webcam'** above to begin live detection.")

# --------------------------------------------
# TAB 2: IMAGE UPLOAD & SNAPSHOT
# --------------------------------------------
with tab2:
    st.subheader("📁 Image Upload & Snapshot Detection")
    st.write("Upload an image file or take a picture with your browser camera.")

    input_mode = st.radio("Input Source", ["Upload Image File", "Browser Camera Snapshot"], horizontal=True)
    target_image = None

    if input_mode == "Upload Image File":
        uploaded = st.file_uploader("Upload an image (JPG, PNG)", type=["jpg", "jpeg", "png"])
        if uploaded is not None:
            target_image = Image.open(uploaded).convert("RGB")
    else:
        photo = st.camera_input("Take a photo")
        if photo is not None:
            target_image = Image.open(photo).convert("RGB")

    if target_image is not None:
        frame_bgr = cv.cvtColor(np.array(target_image), cv.COLOR_RGB2BGR)
        annotated_bgr, detections = detect_on_frame(
            frame_bgr,
            conf_threshold=conf_slider,
            iou_threshold=iou_slider
        )
        annotated_rgb = cv.cvtColor(annotated_bgr, cv.COLOR_BGR2RGB)

        col_img1, col_img2 = st.columns(2)
        with col_img1:
            show_img(st, target_image, caption="Original Image")
        with col_img2:
            show_img(st, annotated_rgb, caption="YOLOv8 Detection")

        st.subheader("📊 Detection Summary")
        if not detections:
            st.warning(f"No gestures detected at {conf_slider:.0%} confidence. Try lowering the threshold in the sidebar.")
        else:
            st.success(f"Detected {len(detections)} gesture(s):")
            for d in detections:
                info = CLASS_INFO.get(d["class"], {"emoji": "🎯"})
                st.write(f"- {info['emoji']} **{d['class'].upper()}** — Confidence: **{d['confidence']:.1%}**")

# --------------------------------------------
# TAB 3: 10-PHOTO TESTING & INVESTIGATION REPORT
# --------------------------------------------
with tab3:
    st.subheader("🧪 10-Photo Model Testing & Investigation Suite")
    st.markdown("""
    Test your trained YOLOv8 model under **10 real-world conditions** (illumination, background, motion blur, occlusions, distractors),
    inspect per-photo detection and confidence, and automatically compile your **Investigation Note Section**.
    """)

    from evaluate_hand_photos import CONDITIONS, run_evaluation, generate_report, TEST_DIR, RESULTS_DIR, REPORT_FILE

    os.makedirs(TEST_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Condition Selector
    condition_names = [f"#{c['id']:02d}: {c['title']}" for c in CONDITIONS]
    selected_cond_label = st.selectbox("🎯 Select Condition to Capture/Upload:", condition_names)
    selected_idx = condition_names.index(selected_cond_label)
    cur_cond = CONDITIONS[selected_idx]

    # Show condition guidelines
    st.info(f"**Instructions for Photo #{cur_cond['id']:02d} ({cur_cond['title']}):**\n\n"
            f"📌 {cur_cond['instructions']}\n\n"
            f"💡 *Purpose / Condition:* {cur_cond['condition_desc']}")

    col_input, col_preview = st.columns([1, 1])

    with col_input:
        capture_choice = st.radio("Capture Method:", ["Webcam Snapshot", "Upload File"], horizontal=True, key=f"src_{cur_cond['id']}")
        new_photo = None
        if capture_choice == "Webcam Snapshot":
            cam_shot = st.camera_input("Snap hand photo", key=f"cam_shot_{cur_cond['id']}")
            if cam_shot:
                new_photo = Image.open(cam_shot).convert("RGB")
        else:
            up_file = st.file_uploader("Upload hand photo", type=["jpg", "jpeg", "png"], key=f"up_file_{cur_cond['id']}")
            if up_file:
                new_photo = Image.open(up_file).convert("RGB")

        if new_photo is not None:
            if st.button(f"💾 Save & Evaluate Photo #{cur_cond['id']:02d}", type="primary"):
                save_dest = os.path.join(TEST_DIR, f"{cur_cond['name']}.jpg")
                new_photo.save(save_dest)
                st.success(f"✅ Saved photo to `{save_dest}`!")
                st.rerun()

    # Check if this condition's photo is already captured
    existing_file = None
    for ext in [".jpg", ".jpeg", ".png"]:
        c_path = os.path.join(TEST_DIR, f"{cur_cond['name']}{ext}")
        if os.path.exists(c_path):
            existing_file = c_path
            break

    with col_preview:
        if existing_file:
            st.markdown(f"**Current Photo #{cur_cond['id']:02d}:**")
            current_img = Image.open(existing_file)
            show_img(st, current_img, caption=f"Captured: {cur_cond['title']}")
            
            # Quick preview detection
            bgr = cv.imread(existing_file)
            if bgr is not None:
                ann_bgr, dets = detect_on_frame(bgr, conf_threshold=conf_slider, iou_threshold=iou_slider)
                ann_rgb = cv.cvtColor(ann_bgr, cv.COLOR_BGR2RGB)
                show_img(st, ann_rgb, caption="YOLOv8 Detection Result")
                if dets:
                    st.write(f"**Detections:** {len(dets)} | **Top:** {dets[0]['class'].upper()} ({dets[0]['confidence']:.1%})")
                else:
                    st.warning("No gesture detected at current confidence threshold.")
        else:
            st.warning("⚠️ No photo captured yet for this condition.")

    st.divider()

    # Progress and All 10 Photos Grid
    st.subheader("📋 Dataset Progress (10 Conditions)")
    all_captured = 0
    cols = st.columns(5)
    for i, c in enumerate(CONDITIONS):
        c_file = None
        for ext in [".jpg", ".jpeg", ".png"]:
            cand = os.path.join(TEST_DIR, f"{c['name']}{ext}")
            if os.path.exists(cand):
                c_file = cand
                break
        
        with cols[i % 5]:
            if c_file:
                all_captured += 1
                thumb = Image.open(c_file)
                st.image(thumb, caption=f"#{c['id']}: {c['title'][:12]}", use_column_width=True)
                st.caption("✅ Captured")
            else:
                st.markdown(f"**#{c['id']}: {c['title']}**")
                st.caption("❌ Missing")

    st.progress(all_captured / 10.0, text=f"Captured {all_captured} of 10 Photos")

    st.divider()

    # Actions: Run Full Evaluation & Generate Report
    st.subheader("📑 Generate Investigation Report")
    
    col_btn1, col_btn2 = st.columns([1, 2])
    with col_btn1:
        run_full = st.button("🚀 Run Evaluation on All Photos", type="primary")

    if run_full or os.path.exists(os.path.join(RESULTS_DIR, "summary.json")):
        if run_full:
            with st.spinner("Running YOLOv8 inference across all 10 conditions..."):
                results_data = run_evaluation(conf_threshold=conf_slider)
                report_path = generate_report(results_data)
                st.success("🎉 Evaluation complete and report generated!")

        summary_json_path = os.path.join(RESULTS_DIR, "summary.json")
        if os.path.exists(summary_json_path):
            with open(summary_json_path, "r") as f:
                results_data = json.load(f)

            # Display table of findings
            st.markdown("### 📊 What You Found (Results Table)")
            table_data = []
            for r in results_data:
                table_data.append({
                    "Photo": f"#{r['id']:02d}",
                    "Condition": r['title'],
                    "Detections": r.get('num_detections', 0),
                    "Primary Result": r.get('primary_result', 'N/A'),
                    "Confidence": f"{r.get('max_confidence', 0):.1%}",
                    "False Positives": r.get('false_positive', 'None')
                })
            st.dataframe(table_data, use_container_width=True)

        if os.path.exists(REPORT_FILE):
            with open(REPORT_FILE, "r", encoding="utf-8") as f:
                report_content = f.read()

            st.download_button(
                label="📥 Download investigation_report.md",
                data=report_content,
                file_name="investigation_report.md",
                mime="text/markdown"
            )

            with st.expander("👁️ View Full Investigation Note Section Report", expanded=True):
                st.markdown(report_content)