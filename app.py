import os
import uuid
import cv2
from flask import Flask, jsonify, render_template, request, send_from_directory
from ultralytics import YOLO

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
RESULT_FOLDER = os.path.join(BASE_DIR, "static", "results")
MEDIA_FOLDER = os.path.join(BASE_DIR, "static", "media")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)
os.makedirs(MEDIA_FOLDER, exist_ok=True)

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".avi"}

PLASTIC_MODEL_PATH = os.path.join(MODELS_DIR, "marine_plastic.pt")
OIL_MODEL_PATH = os.path.join(MODELS_DIR, "oil_spill.pt")


def load_yolo_model(custom_path, fallback="yolov8n.pt"):
    if os.path.exists(custom_path):
        print(f"[BlueEcho] Loaded custom weights: {custom_path}")
        return YOLO(custom_path)
    print(f"[BlueEcho] WARNING: Custom weights not found at {custom_path}; falling back to '{fallback}'")
    return YOLO(fallback)


plastic_model = load_yolo_model(PLASTIC_MODEL_PATH, fallback="yolov8n.pt")
oil_model = (
    load_yolo_model(OIL_MODEL_PATH, fallback="yolov8n.pt")
    if os.path.exists(OIL_MODEL_PATH)
    else None
)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/trends")
def api_trends():
    return jsonify([
        {
            "region": "Bay of Bengal",
            "lat": 14.5,
            "lon": 87.0,
            "severity_index": 78,
            "predicted_spread": 82,
            "mitigation": "Deploy river-mouth floating plastic booms and expand coastal waste interception.",
        },
        {
            "region": "Arabian Sea",
            "lat": 16.0,
            "lon": 66.5,
            "severity_index": 69,
            "predicted_spread": 73,
            "mitigation": "Increase shipping-lane spill surveillance and pre-stage containment skimmers.",
        },
        {
            "region": "Indian Ocean South",
            "lat": 7.5,
            "lon": 77.0,
            "severity_index": 58,
            "predicted_spread": 62,
            "mitigation": "Monitor gyre drift corridors and coordinate port-level cleanup patrols.",
        },
    ])


@app.route("/api/detect", methods=["POST"])
def api_detect():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    file = request.files["image"]
    if not file or file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    ext = os.path.splitext(file.filename)[1].lower() or ".jpg"
    if ext not in ALLOWED_IMAGE_EXTS:
        return jsonify({"error": f"Unsupported image format '{ext}'. Use JPG, PNG, or WEBP."}), 400

    mode = request.form.get("mode", "plastic").strip().lower()
    if mode == "oil":
        if oil_model is None:
            return jsonify({
                "error": "oil_spill.pt not found in models/. Place weights at models\\oil_spill.pt and restart app.py."
            }), 400
        active_model = oil_model
        mode_label = "Oil Spill Segmentation"
    else:
        active_model = plastic_model
        mode_label = "Plastic Detection"

    unique_id = uuid.uuid4().hex
    upload_path = os.path.join(UPLOAD_FOLDER, f"{unique_id}{ext}")
    result_filename = f"{unique_id}_out.jpg"
    result_path = os.path.join(RESULT_FOLDER, result_filename)
    file.save(upload_path)

    results = active_model.predict(source=upload_path, imgsz=640, conf=0.08, verbose=False)
    res = results[0]
    cv2.imwrite(result_path, res.plot())

    labels = []
    for box in res.boxes:
        cls_id = int(box.cls[0])
        labels.append(res.names.get(cls_id, str(cls_id)))

    unique_labels = sorted(set(labels))
    count = len(labels)

    return jsonify({
        "mode": mode,
        "count": count,
        "unique_labels": unique_labels,
        "image_url": f"/static/results/{result_filename}",
        "explanation": f"[{mode_label}] Detected {count} object(s) ({', '.join(unique_labels) if unique_labels else 'none'}) at confidence >= 0.08.",
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    body = request.get_json(silent=True) or {}
    days = max(1, min(30, int(body.get("days", 7))))
    factor = 1 + (days - 1) * 0.02

    predictions = [
        {"region": "Bay of Bengal", "lat": 14.5, "lon": 87.0, "predicted_spread": min(98, round(80 * factor, 1))},
        {"region": "Arabian Sea", "lat": 16.0, "lon": 66.5, "predicted_spread": min(98, round(71 * factor, 1))},
        {"region": "Indian Ocean South", "lat": 7.5, "lon": 77.0, "predicted_spread": min(98, round(60 * factor, 1))},
    ]
    return jsonify({"days": days, "predictions": predictions})


@app.route("/api/upload-video", methods=["POST"])
def api_upload_video():
    if "video" not in request.files:
        return jsonify({"error": "No video file provided."}), 400

    file = request.files["video"]
    if not file or file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    ext = os.path.splitext(file.filename)[1].lower() or ".mp4"
    if ext not in ALLOWED_VIDEO_EXTS:
        return jsonify({"error": f"Unsupported video format '{ext}'. Use MP4, MOV, WEBM, or AVI."}), 400

    filename = f"awareness_{uuid.uuid4().hex}{ext}"
    file.save(os.path.join(MEDIA_FOLDER, filename))
    return jsonify({"video_url": f"/static/media/{filename}"})


@app.route("/static/results/<path:filename>")
def serve_result(filename):
    return send_from_directory(RESULT_FOLDER, filename)


@app.route("/static/media/<path:filename>")
def serve_media(filename):
    return send_from_directory(MEDIA_FOLDER, filename)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
