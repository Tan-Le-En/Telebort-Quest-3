# Project 06 — Custom YOLOv8 Object Detection

> **🛠️ Stack for this lesson** — Python / Ultralytics YOLOv8 / OpenCV · Part 1 trains in Google Colab; Part 2 runs locally in VS Code (webcam).
> 📥 Template: [/learn/ai2/template/project-06-yolov8-object-detection](/learn/ai2/template/project-06-yolov8-object-detection)

A two-part project that takes you through the full custom-model loop: fine-tune YOLOv8 on a Rock-Paper-Scissors dataset (~1700 labeled images), then deploy the trained weights for both still-image and live-webcam detection. The same pattern scales to any custom dataset on Roboflow.

**Time:** ~3–4 hours (Part 1: 1–2h training, Part 2: 2h coding) · **Concept:** Concept 17

---

## What You'll Build

A custom rock/paper/scissors detector and two deployment scripts. 8 outcome-driven TODOs:

| Part | Focus | Outcome |
|------|-------|---------|
| 1. Train | Colab notebook | YOLO fine-tunes for 10 epochs; `model.zip` downloads with the trained weights |
| 2. Deploy (image) | Local script | Trained model loaded; bounding boxes drawn on a test image |
| 2. Deploy (webcam) | Local script | Real-time hand-gesture detection from the local webcam |

Read each file, infer what the TODO needs, and write it. There are no commented-out answers.

## Run It

```python
# Part 1 — Colab (part1-training.ipynb)
!pip install ultralytics
# Run cells top-to-bottom; download model.zip at the end
```

```bash
# Part 2 — Local (part2-vscode/)
unzip ../model.zip -d content/
pip install -r requirements.txt
python object_detection_image.py
python object_detection_webcam.py
```

## 🔬 Data Investigation

> **📓 Where this lives now:** open your lesson note for this activity.
> Click **Take Notes** at the top of the lesson page if you don't already have a note —
> it creates one titled `<Lesson title> — <COURSE>` with a scaffold pre-filled from
> the lesson headings. Add an H2 section titled **`Investigation`** to that note and put
> your work there. The note persists across devices and is queryable by the AI Tutor.
>
> 💡 **Tip:** open the AI Tutor while viewing your note and ask
> *"help me draft my Investigation findings for [topic]"*. The Tutor will append a draft to your note;
> you can drag it into the **Investigation** section if it lands elsewhere.

**Prompts to answer in your note:**

Fine-tuning on a small custom dataset has predictable failure modes: the model overfits to the training images' lighting, hand color, and angles. AI assistants will train for the requested epochs and report whatever mAP comes out — your job is to test the model under conditions it wasn't trained on.

1. **What you checked.** Validation mAP@0.5 and mAP@0.5:0.95 from `model.val()`. Test on at least 3 conditions: bright light, dim light, your own hand vs a friend's hand, different background.
2. **What you found.** Where did the model misclassify? Did it confuse paper for rock? Did it fail to detect at low contrast?
3. **What you fixed.** Did you collect a few extra images and retrain? Did you adjust the confidence threshold at inference?
4. **What this would mean in production.** A robust deployment needs more than 1700 images — what would you collect next?

"mAP > 0.5" earns 0 — show the failure-mode analysis.

## Verify

Your project is done when:

- [ ] Part 1 notebook runs all cells; training completes 10 epochs without crashing.
- [ ] `model.val()` reports mAP@0.5 above 0.5.
- [ ] `model.zip` downloads and unpacks into `part2-vscode/content/runs/detect/train/weights/best.pt`.
- [ ] `object_detection_image.py` draws boxes on a test rock/paper/scissors image with class + confidence labels.
- [ ] `object_detection_webcam.py` runs at usable FPS (≥ 5) on your local CPU and tracks hand gestures.
- [ ] Pressing `q` exits the webcam loop cleanly with `video.release()` + `cv.destroyAllWindows()`.
- [ ] Investigation section in your lesson note covers off-distribution stress tests.

## Stretch

Pick one and note what you tried in your reflection:
- Wrap the webcam script in a Streamlit app with a "Start" / "Stop" button.
- Add a simple game loop: computer picks randomly, your detected gesture is your move, score is kept.
- Train a second model on a different Roboflow dataset (e.g. mask detection, traffic signs) and compare training time and mAP.

## 🪞 Reflect on Your Work

Answer in 2-3 sentences each, in this README under your TODO commits. Your tutor reads these as part of grading.

1. **What did you learn that you didn't know before?** Name the most surprising thing — a bug you hit, a syntax quirk, a way the model failed on a hand it should have recognized.
2. **How did you collaborate with AI?** If you used Claude / ChatGPT / Cursor / Copilot, what part of the work did *you* contribute — the prompt, the verification, the design decision, the bug-fix? If you didn't use AI, what was the hardest thing to figure out alone?
3. **How do you know your code works?** Describe one specific thing you did to confirm — a confusion matrix from `model.val()` you read, a webcam screenshot you saved, an off-distribution test you ran.

> AI is a great collaborator. Owning your thinking, verifying the output, and explaining your design choices is what *learning* looks like in this course.

## Submit

When the Verify checklist is green, head to **[/learn/ai2/certification](/learn/ai2/certification)** and submit your trained model link and both Part 2 scripts; your Investigation note section will be graded from your Knowledge Notebook.

<!-- claude-template-fix: readme-v3 -->

<!-- claude-template-fix: notes-migration-v1 -->
