"""Main Flask application for AI-Based Road Damage Detection and Severity Assessment."""

from __future__ import annotations

import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import cv2
from flask import (
    Flask,
    Response,
    abort,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    send_from_directory,
    url_for,
)

import config
from database import db
from detection.camera import get_camera_manager
from detection.detector import get_detector
from utils.file_utils import (
    ensure_directories,
    generate_unique_filename,
    save_uploaded_file,
)
from utils.helpers import generate_pdf_report
from utils.metrics import load_evaluation_metrics


def create_app() -> Flask:
    """Initialize directories, config, database, detector, and Flask routes."""
    ensure_directories()
    config.load_config()
    db.init_db()
    get_detector()

    app = Flask(__name__)
    app.secret_key = os.environ.get("FLASK_SECRET_KEY", "road-damage-ai-secret-key-2026")
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_CONTENT_LENGTH

    # In-memory registry of background video processing jobs
    video_jobs: dict[str, dict[str, Any]] = {}
    video_jobs_lock = threading.Lock()

    @app.context_processor
    def inject_globals() -> dict[str, Any]:
        detector_status = get_detector().get_status()
        return {
            "model_status": detector_status,
            "active_config": config.get_config(),
            "current_endpoint": request.endpoint or "",
        }

    # ------------------------------------------------------------------
    # Main Page Routes
    # ------------------------------------------------------------------

    @app.route("/")
    def index():
        stats = db.get_dashboard_stats()
        return render_template("index.html", stats=stats)

    @app.route("/dashboard")
    def dashboard():
        stats = db.get_dashboard_stats()
        analytics = db.get_analytics_data("day")
        return render_template("dashboard.html", stats=stats, analytics=analytics)

    @app.route("/camera")
    def camera():
        cam_status = get_camera_manager().get_status()
        return render_template("camera.html", cam_status=cam_status)

    @app.route("/video_feed")
    def video_feed():
        return Response(
            get_camera_manager().generate_mjpeg(),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.route("/detect", methods=["GET", "POST"])
    def detect():
        detector = get_detector()
        if request.method == "GET":
            return render_template("detect.html", result=None, error=None)

        if not detector.is_loaded:
            return (
                render_template(
                    "detect.html",
                    result=None,
                    error=detector.get_status().get("error"),
                ),
                503,
            )

        file_obj = request.files.get("image")
        ok, msg, saved_upload = save_uploaded_file(
            file_obj,
            dest_dir=config.UPLOAD_FOLDER,
            allowed_extensions=config.ALLOWED_IMAGE_EXTENSIONS,
            max_bytes=config.MAX_IMAGE_SIZE_BYTES,
            prefix="img",
        )
        if not ok or saved_upload is None:
            return render_template("detect.html", result=None, error=msg), 400

        frame = cv2.imread(str(saved_upload))
        if frame is None or frame.size == 0:
            try:
                saved_upload.unlink(missing_ok=True)
            except OSError:
                pass
            return (
                render_template(
                    "detect.html",
                    result=None,
                    error="Uploaded file could not be decoded as a valid image.",
                ),
                400,
            )

        try:
            start_t = time.perf_counter()
            annotated_frame, detections = detector.detect_frame(frame)
            inference_ms = round((time.perf_counter() - start_t) * 1000.0, 1)
        except Exception:
            return (
                render_template(
                    "detect.html",
                    result=None,
                    error="An error occurred while running AI inference on the image.",
                ),
                500,
            )

        out_name = generate_unique_filename("det", "jpg")
        out_path = Path(config.RESULTS_FOLDER) / out_name
        cv2.imwrite(str(out_path), annotated_frame)

        img_h, img_w = frame.shape[:2]
        rel_out = f"results/{out_name}"
        rel_orig = f"uploads/{saved_upload.name}"

        inserted_ids: list[int] = []
        if detections:
            inserted_ids = db.insert_detections(
                detections=detections,
                image_path=rel_out,
                original_path=rel_orig,
                source="image",
                image_width=img_w,
                image_height=img_h,
            )
            for det, rec_id in zip(detections, inserted_ids):
                det["record_id"] = rec_id

        result_payload = {
            "annotated_image": rel_out,
            "original_image": rel_orig,
            "detections": detections,
            "detection_count": len(detections),
            "inference_ms": inference_ms,
            "image_width": img_w,
            "image_height": img_h,
            "record_ids": inserted_ids,
        }
        return render_template("detect.html", result=result_payload, error=None)

    @app.route("/video", methods=["GET", "POST"])
    def video():
        detector = get_detector()
        if request.method == "GET":
            return render_template("video.html", job=None, error=None)

        if not detector.is_loaded:
            err = detector.get_status().get("error")
            if request.headers.get("X-Requested-With") == "XMLHttpRequest":
                return jsonify({"ok": False, "error": err}), 503
            return render_template("video.html", job=None, error=err), 503

        file_obj = request.files.get("video")
        ok, msg, saved_video = save_uploaded_file(
            file_obj,
            dest_dir=config.UPLOAD_FOLDER,
            allowed_extensions=config.ALLOWED_VIDEO_EXTENSIONS,
            max_bytes=config.MAX_VIDEO_SIZE_BYTES,
            prefix="vid",
        )
        if not ok or saved_video is None:
            if request.headers.get("X-Requested-With") == "XMLHttpRequest":
                return jsonify({"ok": False, "error": msg}), 400
            return render_template("video.html", job=None, error=msg), 400

        # Verify OpenCV can open the uploaded video and read at least one frame
        probe_cap = cv2.VideoCapture(str(saved_video))
        if not probe_cap.isOpened():
            probe_cap.release()
            saved_video.unlink(missing_ok=True)
            err = "Uploaded file could not be opened as a valid video."
            if request.headers.get("X-Requested-With") == "XMLHttpRequest":
                return jsonify({"ok": False, "error": err}), 400
            return render_template("video.html", job=None, error=err), 400

        ok_frame, first_frame = probe_cap.read()
        total_frames = int(probe_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps_in = float(probe_cap.get(cv2.CAP_PROP_FPS) or 0.0)
        probe_cap.release()

        if not ok_frame or first_frame is None:
            saved_video.unlink(missing_ok=True)
            err = "Video contains no readable frames."
            if request.headers.get("X-Requested-With") == "XMLHttpRequest":
                return jsonify({"ok": False, "error": err}), 400
            return render_template("video.html", job=None, error=err), 400

        job_id = uuid.uuid4().hex[:12]
        with video_jobs_lock:
            video_jobs[job_id] = {
                "job_id": job_id,
                "status": "processing",
                "processed_frames": 0,
                "total_frames": max(1, total_frames),
                "progress_pct": 0,
                "fps_processing": 0.0,
                "total_detections": 0,
                "damage_summary": {},
                "severity_summary": {"LOW": 0, "MEDIUM": 0, "HIGH": 0},
                "output_video": None,
                "keyframes": [],
                "error": None,
            }

        worker = threading.Thread(
            target=_process_video_job,
            args=(job_id, saved_video, fps_in, video_jobs, video_jobs_lock),
            daemon=True,
        )
        worker.start()

        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"ok": True, "job_id": job_id})
        return render_template("video.html", job=video_jobs[job_id], error=None)

    @app.route("/history")
    def history():
        search = request.args.get("search", "").strip()
        severity = request.args.get("severity", "").strip()
        source = request.args.get("source", "").strip()
        damage_type = request.args.get("damage_type", "").strip()

        data = db.get_detections(
            search=search,
            severity=severity,
            source=source,
            damage_type=damage_type,
            limit=300,
        )
        damage_types = db.get_distinct_damage_types()
        return render_template(
            "history.html",
            records=data["items"],
            total=data["total"],
            damage_types=damage_types,
            filters={
                "search": search,
                "severity": severity,
                "source": source,
                "damage_type": damage_type,
            },
        )

    @app.route("/analytics")
    def analytics():
        period = request.args.get("period", "day")
        analytics_data = db.get_analytics_data(period=period)
        return render_template("analytics.html", analytics=analytics_data)

    @app.route("/performance")
    def performance():
        metrics = load_evaluation_metrics()
        return render_template("performance.html", metrics=metrics)

    @app.route("/reports")
    def reports():
        data = db.get_detections(limit=100)
        return render_template("reports.html", records=data["items"])

    @app.route("/reports/download/<int:det_id>")
    def download_report(det_id: int):
        record = db.get_detection_by_id(det_id)
        if not record:
            flash("Detection record not found.", "error")
            return redirect(url_for("reports"))
        try:
            pdf_path = generate_pdf_report(record)
            return send_file(
                str(pdf_path),
                as_attachment=True,
                download_name=pdf_path.name,
                mimetype="application/pdf",
            )
        except Exception:
            flash("Unable to generate PDF report for this detection.", "error")
            return redirect(url_for("reports"))

    @app.route("/about")
    def about():
        return render_template("about.html")

    @app.route("/settings", methods=["GET", "POST"])
    def settings():
        if request.method == "POST":
            action = request.form.get("action", "save")
            if action == "reset":
                cfg = config.reset_config()
                flash("Settings restored to defaults.", "success")
                return render_template("settings.html", cfg=cfg)

            ok, msg, cfg = config.save_config(request.form.to_dict())
            flash(msg, "success" if ok else "error")
            return render_template("settings.html", cfg=cfg)

        return render_template("settings.html", cfg=config.get_config())

    # ------------------------------------------------------------------
    # Media Serving (Restricted to safe directories)
    # ------------------------------------------------------------------

    @app.route("/media/<folder>/<path:filename>")
    def serve_media(folder: str, filename: str):
        allowed_dirs = {
            "results": config.RESULTS_FOLDER,
            "uploads": config.UPLOAD_FOLDER,
            "reports": config.REPORTS_FOLDER,
            "runs": config.RUNS_FOLDER,
        }
        target_dir = allowed_dirs.get(folder)
        if not target_dir:
            abort(404)
        return send_from_directory(target_dir, filename)

    # ------------------------------------------------------------------
    # JSON API Endpoints
    # ------------------------------------------------------------------

    @app.route("/api/model-status")
    def api_model_status():
        return jsonify(get_detector().get_status())

    @app.route("/api/model/reload", methods=["POST"])
    def api_model_reload():
        detector = get_detector()
        loaded = detector.load_model()
        status = detector.get_status()
        return jsonify({"ok": loaded, **status}), (200 if loaded else 404)

    @app.route("/api/camera/start", methods=["POST"])
    def api_camera_start():
        payload = request.get_json(silent=True) or {}
        cam_idx = payload.get("camera_index")
        if cam_idx is not None:
            try:
                cam_idx = int(cam_idx)
            except (TypeError, ValueError):
                return jsonify({"ok": False, "error": "Invalid camera index."}), 400
        ok, msg = get_camera_manager().start_camera(cam_idx)
        status = get_camera_manager().get_status()
        return jsonify({"ok": ok, "message": msg, **status}), (200 if ok else 503)

    @app.route("/api/camera/stop", methods=["POST"])
    def api_camera_stop():
        ok, msg = get_camera_manager().stop_camera()
        status = get_camera_manager().get_status()
        return jsonify({"ok": ok, "message": msg, **status})

    @app.route("/api/detection/start", methods=["POST"])
    def api_detection_start():
        ok, msg = get_camera_manager().start_detection()
        status = get_camera_manager().get_status()
        code = 200 if ok else (503 if not status["model_loaded"] else 400)
        return jsonify({"ok": ok, "message": msg, **status}), code

    @app.route("/api/detection/stop", methods=["POST"])
    def api_detection_stop():
        ok, msg = get_camera_manager().stop_detection()
        status = get_camera_manager().get_status()
        return jsonify({"ok": ok, "message": msg, **status})

    @app.route("/api/camera/status")
    def api_camera_status():
        return jsonify(get_camera_manager().get_status())

    @app.route("/api/video/status/<job_id>")
    def api_video_status(job_id: str):
        with video_jobs_lock:
            job = video_jobs.get(job_id)
            if not job:
                return jsonify({"ok": False, "error": "Video job not found."}), 404
            return jsonify({"ok": True, **job})

    @app.route("/api/dashboard")
    def api_dashboard():
        return jsonify(db.get_dashboard_stats())

    @app.route("/api/analytics")
    def api_analytics():
        period = request.args.get("period", "day")
        return jsonify(db.get_analytics_data(period=period))

    @app.route("/api/history")
    def api_history():
        search = request.args.get("search", "")
        severity = request.args.get("severity", "")
        source = request.args.get("source", "")
        damage_type = request.args.get("damage_type", "")
        data = db.get_detections(
            search=search,
            severity=severity,
            source=source,
            damage_type=damage_type,
        )
        return jsonify(data)

    @app.route("/api/history/<int:det_id>", methods=["GET"])
    def api_history_detail(det_id: int):
        rec = db.get_detection_by_id(det_id)
        if not rec:
            return jsonify({"ok": False, "error": "Record not found."}), 404
        return jsonify({"ok": True, "record": rec})

    @app.route("/api/history/<int:det_id>", methods=["DELETE"])
    def api_history_delete(det_id: int):
        deleted = db.delete_detection(det_id)
        if not deleted:
            return jsonify({"ok": False, "error": "Record not found."}), 404
        return jsonify({"ok": True, "deleted_id": det_id})

    @app.route("/api/history/clear", methods=["POST"])
    def api_history_clear():
        removed = db.clear_history()
        return jsonify({"ok": True, "removed": removed})

    # ------------------------------------------------------------------
    # Friendly Error Handlers (No raw stack traces exposed to users)
    # ------------------------------------------------------------------

    @app.errorhandler(400)
    def handle_400(_err):
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": "Bad request."}), 400
        return render_template("error.html", code=400, title="Bad Request", message="The request could not be processed."), 400

    @app.errorhandler(404)
    def handle_404(_err):
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": "Resource not found."}), 404
        return render_template("error.html", code=404, title="Page Not Found", message="The requested page or resource does not exist."), 404

    @app.errorhandler(413)
    def handle_413(_err):
        max_mb = round(config.MAX_CONTENT_LENGTH / (1024 * 1024), 1)
        msg = f"Uploaded file exceeds the maximum limit of {max_mb} MB."
        if request.path.startswith("/api/") or request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"ok": False, "error": msg}), 413
        return render_template("error.html", code=413, title="File Too Large", message=msg), 413

    @app.errorhandler(500)
    def handle_500(_err):
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": "Internal server error."}), 500
        return render_template("error.html", code=500, title="Unexpected Error", message="An internal error occurred. Please try again."), 500

    return app


def _process_video_job(
    job_id: str,
    video_path: Path,
    fps_in: float,
    video_jobs: dict[str, dict[str, Any]],
    video_jobs_lock: threading.Lock,
) -> None:
    """Background worker that processes each video frame through YOLO + severity assessment."""
    detector = get_detector()
    cap = cv2.VideoCapture(str(video_path))
    writer = None

    try:
        if not cap.isOpened():
            raise RuntimeError("Could not open uploaded video for processing.")

        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        out_fps = fps_in if 1.0 <= fps_in <= 60.0 else 24.0

        # Resize wide 4K/1080p inputs proportionally so laptop CPU stays responsive
        scale = 1.0
        if orig_w > config.VIDEO_PROCESS_MAX_WIDTH:
            scale = config.VIDEO_PROCESS_MAX_WIDTH / float(orig_w)
        proc_w = max(2, int(round(orig_w * scale)) // 2 * 2)
        proc_h = max(2, int(round(orig_h * scale)) // 2 * 2)

        out_name = generate_unique_filename("vid_out", "webm")
        out_path = Path(config.RESULTS_FOLDER) / out_name
        writer = cv2.VideoWriter(
            str(out_path),
            cv2.VideoWriter_fourcc(*"VP80"),
            out_fps,
            (proc_w, proc_h),
        )
        if not writer.isOpened():
            writer.release()
            out_name = generate_unique_filename("vid_out", "mp4")
            out_path = Path(config.RESULTS_FOLDER) / out_name
            writer = cv2.VideoWriter(
                str(out_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                out_fps,
                (proc_w, proc_h),
            )

        if not writer.isOpened():
            raise RuntimeError("Failed to initialize output video encoder.")

        processed = 0
        total_detections = 0
        damage_summary: dict[str, int] = {}
        severity_summary = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
        keyframes: list[dict[str, Any]] = []
        last_keyframe_idx = -999
        keyframe_stride = max(1, int(round(out_fps * 1.5)))  # At most 1 DB/keyframe log every ~1.5s of video
        t_start = time.perf_counter()

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if frame.shape[1] != proc_w or frame.shape[0] != proc_h:
                frame = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_AREA)

            annotated, detections = detector.detect_frame(frame)
            writer.write(annotated)
            processed += 1

            if detections:
                total_detections += len(detections)
                for d in detections:
                    cls_name = d["class_name"]
                    sev = d["severity"]
                    damage_summary[cls_name] = damage_summary.get(cls_name, 0) + 1
                    severity_summary[sev] = severity_summary.get(sev, 0) + 1

                # Save representative annotated keyframe + log to SQLite
                if processed - last_keyframe_idx >= keyframe_stride:
                    last_keyframe_idx = processed
                    kf_name = generate_unique_filename("vkf", "jpg")
                    kf_path = Path(config.RESULTS_FOLDER) / kf_name
                    cv2.imwrite(str(kf_path), annotated)
                    rel_kf = f"results/{kf_name}"
                    rec_ids = db.insert_detections(
                        detections=detections,
                        image_path=rel_kf,
                        original_path=f"uploads/{video_path.name}",
                        source="video",
                        image_width=proc_w,
                        image_height=proc_h,
                    )
                    if len(keyframes) < 8:
                        keyframes.append(
                            {
                                "frame_number": processed,
                                "image_path": rel_kf,
                                "detections": detections,
                                "record_ids": rec_ids,
                            }
                        )

            elapsed = max(1e-4, time.perf_counter() - t_start)
            proc_fps = round(processed / elapsed, 1)
            denom = max(processed, total_frames, 1)
            pct = min(99, int(round((processed / denom) * 100)))

            with video_jobs_lock:
                video_jobs[job_id].update(
                    {
                        "processed_frames": processed,
                        "total_frames": max(processed, total_frames),
                        "progress_pct": pct,
                        "fps_processing": proc_fps,
                        "total_detections": total_detections,
                        "damage_summary": dict(damage_summary),
                        "severity_summary": dict(severity_summary),
                    }
                )

        with video_jobs_lock:
            video_jobs[job_id].update(
                {
                    "status": "completed",
                    "processed_frames": processed,
                    "total_frames": processed,
                    "progress_pct": 100,
                    "output_video": f"results/{out_name}",
                    "keyframes": keyframes,
                }
            )
    except Exception as exc:
        with video_jobs_lock:
            video_jobs[job_id].update(
                {
                    "status": "failed",
                    "error": f"Video processing failed: {exc}",
                }
            )
    finally:
        cap.release()
        if writer is not None:
            writer.release()


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)

