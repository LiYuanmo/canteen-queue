from flask import Flask, render_template, Response, jsonify, request, session, redirect, url_for
import cv2
import sys
import os
import time
import numpy as np
import logging
import io
import base64

# Add src to python path to allow imports
sys.path.append(os.path.dirname(__file__))

from src.utils import load_config, setup_logger
from src.detection.detector import QueueDetector
from src.detection.zone_manager import ZoneManager
from src.calibration.fusion_filter import DataFusionFilter
from src.predictor.queuing_theory import WaitTimePredictor
from src.database import DatabaseManager

app = Flask(__name__)
logger = setup_logger()
config = load_config()

# ==================== 应用配置 ====================
app.secret_key = 'canteen_secret_key_123'
config_path = os.path.join(os.path.dirname(__file__), 'config', 'settings.yaml')

# ==================== 核心组件初始化 ====================
db = DatabaseManager(os.path.join(os.path.dirname(__file__), 'canteen.db'))
zone_manager = ZoneManager()
zone_manager.load_zones_from_config(config)
fusion_filter = DataFusionFilter()
predictor = WaitTimePredictor()

# 以下全局变量由 _apply_loaded_config() 在启动时从 settings.yaml 加载
# 修改配置后通过 /api/roi_config 热重载，无需重启服务
detector = None          # QueueDetector: 延迟初始化，权重缺失时不影响 Web 服务启动
camera_source = None     # 摄像头源 (int=设备号, str=视频文件路径)
simulation_mode = False  # True 时使用本地视频而非实时摄像头
camera_ref_width = 640   # 参考分辨率宽（用于坐标归一化）
camera_ref_height = 480  # 参考分辨率高
process_fps = 5          # 检测处理帧率
stream_fps = 15          # 前端推流帧率
video_meta_cache = None  # 视频元数据缓存（避免重复读取）

# ==================== 运行时全局状态 ====================
current_stats = {
    "count": 0,
    "wait_time": 0,
    "congestion": "Unknown",
    "advice": "正在初始化...",
    "time": None,
    "forecast": None,
    "queues": None,
    "dining_count": 0,
    "tracked_ids": []
}

def _ensure_detector():
    """延迟初始化检测器：权重缺失时返回 None，Web 服务仍可启动。"""
    global detector
    if detector is not None:
        return detector

    model_path = config.get('algorithm', {}).get('yolo_model', 'models/weights/yolo26n.pt')
    if not os.path.isabs(model_path):
        model_path = os.path.join(os.path.dirname(__file__), model_path)
    if not os.path.isfile(model_path):
        logger.error("YOLO 权重不存在，检测功能不可用: %s", model_path)
        return None

    detector = QueueDetector(model_path=model_path)
    return detector


def _apply_loaded_config(new_config):
    global config, camera_source, simulation_mode, camera_ref_width, camera_ref_height, process_fps, stream_fps, roi, queue_defs, exclude_rois, dining_zone, algo, predictor, video_meta_cache

    config = new_config
    camera_source = config.get('camera', {}).get('source', 0)
    simulation_mode = config.get('camera', {}).get('simulation', False)
    camera_ref_width = config.get('camera', {}).get('width', 640)
    camera_ref_height = config.get('camera', {}).get('height', 480)
    process_fps = config.get('camera', {}).get('process_fps')
    stream_fps = config.get('camera', {}).get('stream_fps')
    roi = config.get('roi', [100, 100, 500, 400])
    queue_defs = config.get('queues') or []
    exclude_rois = config.get('exclude_rois') or []
    dining_zone = config.get('dining_zone')
    algo = config.get('algorithm', {})
    
    if detector is None:
        _ensure_detector()
    if detector is not None:
        detector.set_params(
            conf_threshold=algo.get('conf_threshold', 0.25),
            imgsz=algo.get('imgsz', 1280),
            min_aspect_ratio=algo.get('min_aspect_ratio', 0.5),
            max_aspect_ratio=algo.get('max_aspect_ratio', 5.0),
            min_height=algo.get('min_height', 15)
        )
    
    zone_manager.load_zones_from_config(config)
    
    # 服务时间单位：settings.yaml 为秒/人，由 predictor 内部换算为 人/分钟
    predictor.set_open_windows(algo.get('window_count', predictor.open_windows))
    predictor.set_service_time(algo.get('avg_service_time', predictor.avg_service_time))
    video_meta_cache = None

_apply_loaded_config(config)


def _normalize_camera_source(src):
    if isinstance(src, int):
        return src, False
    if isinstance(src, str):
        s = src.strip()
        if s.isdigit():
            return int(s), False
        if not os.path.isabs(s):
            s = os.path.join(os.path.dirname(__file__), s)
        return s, os.path.isfile(s)
    return 0, False

def _scale_roi_if_needed(frame, base_roi):
    if not base_roi:
        return None
    h, w = frame.shape[:2]
    if not camera_ref_width or not camera_ref_height:
        return base_roi
    if w == camera_ref_width and h == camera_ref_height:
        return base_roi
    sx = w / float(camera_ref_width)
    sy = h / float(camera_ref_height)
    x1, y1, x2, y2 = base_roi
    return [int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)]

def _scale_rois_if_needed(frame, rois):
    if not rois:
        return []
    return [_scale_roi_if_needed(frame, r) for r in rois if r]

def _point_in_roi(px, py, r):
    if not r:
        return False
    x1, y1, x2, y2 = r
    return x1 <= px <= x2 and y1 <= py <= y2

def _assign_boxes_to_queues(boxes, scaled_queue_defs, scaled_exclude_rois):
    assigned = {}
    total = 0
    filtered = []
    for q in scaled_queue_defs:
        assigned[q["name"]] = 0
    for (x1, y1, x2, y2) in boxes or []:
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        if any(_point_in_roi(cx, cy, r) for r in scaled_exclude_rois):
            continue
        hit = False
        for q in scaled_queue_defs:
            if _point_in_roi(cx, cy, q["roi"]):
                assigned[q["name"]] += 1
                total += 1
                filtered.append((x1, y1, x2, y2))
                hit = True
                break
        if not hit:
            if not scaled_queue_defs:
                total += 1
                filtered.append((x1, y1, x2, y2))
    return total, assigned, filtered

def _make_forecast(count):
    if not predictor.history:
        return [count] * 6
    if len(predictor.history) < 2:
        return [count] * 6
    delta = predictor.history[-1] - predictor.history[-2]
    return [max(0, int(count + delta * (i + 1))) for i in range(6)]

def _get_video_meta():
    global video_meta_cache
    if video_meta_cache is not None:
        return video_meta_cache

    normalized_source, is_file_source = _normalize_camera_source(camera_source)
    if not is_file_source:
        video_meta_cache = {"is_file": False}
        return video_meta_cache

    cap = cv2.VideoCapture(normalized_source)
    if not cap.isOpened():
        video_meta_cache = {"is_file": True, "error": "cannot_open"}
        return video_meta_cache

    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    cap.release()

    logical_fps = float(process_fps) if process_fps and process_fps > 0 else 1.0
    # 实际视频时长（1x速率）= 总帧数 / 实际帧率
    actual_duration_sec = int(round(frames / fps)) if fps > 0 else frames

    video_meta_cache = {
        "is_file": True,
        "frames": frames,
        "fps": fps,
        "logical_fps": logical_fps,
        "actual_duration_sec": actual_duration_sec
    }
    return video_meta_cache

def _compute_stats_from_boxes(boxes, track_ids=None):
    zone_counts, dining_count = zone_manager.count_in_zones(boxes)
    
    raw_total = sum(zone_counts.values())
    
    final_count = fusion_filter.add_measurement(raw_total, entry_flow=None)
    
    wait_time = predictor.predict_wait_time_minutes(final_count)
    congestion = predictor.get_congestion_level(final_count)
    advice = predictor.get_scheduling_advice(final_count)
    
    stats = {
        "count": final_count,
        "wait_time": wait_time,
        "congestion": congestion,
        "advice": advice,
        "time": time.strftime('%H:%M:%S'),
        "forecast": None,
        "queues": zone_counts if zone_counts else None,
        "dining_count": dining_count,
        "tracked_ids": track_ids or []
    }
    
    return stats

def gen_frames():
    """
    Generator function for video streaming.
    """
    global current_stats
    
    if simulation_mode:
        logger.info("Running in SIMULATION mode")
        while True:
            # Create a dummy frame
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(frame, "SIMULATION MODE", (200, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # Simulate random people count (More realistic numbers)
            import random
            sim_raw_count = random.randint(15, 60)
            
            # Predict (using smoothed values)
            predictor.update_history(sim_raw_count)
            smoothed_count = predictor.get_smoothed_count()
            
            # 4. Integrate Team Data (Dynamic calibration)
            # 人工数据接入留待 P1，当前仅用检测值进入融合
            
            final_count = fusion_filter.add_measurement(smoothed_count)
            wait_time = predictor.predict_wait_time_minutes(final_count)
            # Make sure to use the new thresholds
            congestion = predictor.get_congestion_level(final_count)
            advice = predictor.get_scheduling_advice(final_count)
            
            # Generate mock forecast for 10m, 20m, 30m, 40m, 50m, 60m
            forecast = [max(0, final_count + random.randint(-5, 5)) for _ in range(6)]
            
            current_stats = {
                "count": final_count,
                "wait_time": wait_time,
                "congestion": congestion,
                "advice": advice,
                "time": time.strftime('%H:%M:%S'),
                "forecast": forecast
            }
            
            # Draw ROI for realism
            if roi:
                cv2.rectangle(frame, (roi[0], roi[1]), (roi[2], roi[3]), (255, 0, 0), 2)
            
            # Draw mock persons
            for i in range(sim_raw_count):
                cx = random.randint(roi[0], roi[2]-20)
                cy = random.randint(roi[1], roi[3]-20)
                cv2.rectangle(frame, (cx, cy), (cx+20, cy+40), (0, 255, 0), 2)

            ret, buffer = cv2.imencode('.jpg', frame)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(1) # Slow down simulation

    if detector is None:
        logger.error("检测器不可用，视频流已停止")
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(frame, "Detector Unavailable", (140, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        return

    normalized_source, is_file_source = _normalize_camera_source(camera_source)
    cap = cv2.VideoCapture(normalized_source)
    
    if not cap.isOpened():
        logger.error(f"Cannot open camera source: {normalized_source}")
        # Fallback to a static error frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(frame, "Camera Error", (200, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        ret, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        return

    roi_scaled = False
    last_detect_ts = 0.0
    detect_interval = 1.0 / float(process_fps) if process_fps and process_fps > 0 else 0.0
    last_boxes = []
    stream_interval = None
    native_fps = cap.get(cv2.CAP_PROP_FPS) if is_file_source else None
    fps_for_stream = None
    if is_file_source and native_fps and native_fps > 0:
        fps_for_stream = native_fps
    elif stream_fps and stream_fps > 0:
        fps_for_stream = stream_fps
    if fps_for_stream and fps_for_stream > 0:
        stream_interval = 1.0 / float(fps_for_stream)
    last_stream_ts = 0.0

    while True:
        success, frame = cap.read()
        if not success:
            if is_file_source:
                cap.release()
                cap = cv2.VideoCapture(normalized_source)
                if not cap.isOpened():
                    break
                continue
            break

        now = time.monotonic()
        if stream_interval is not None:
            if last_stream_ts > 0:
                target_ts = last_stream_ts + stream_interval
                if now < target_ts:
                    time.sleep(target_ts - now)
                    now = time.monotonic()
            last_stream_ts = now

        if not roi_scaled:
            scaled_roi = _scale_roi_if_needed(frame, roi)
            detector.set_roi(scaled_roi)
            if camera_ref_height:
                sy = frame.shape[0] / float(camera_ref_height)
                detector.set_params(min_height=max(1, int(algo.get('min_height', 40) * sy)))
            roi_scaled = True

        if detect_interval == 0.0 or now - last_detect_ts >= detect_interval:
            raw_count, boxes, track_ids = detector.detect_queue(frame)
            last_boxes = boxes
            last_track_ids = track_ids

            stats = _compute_stats_from_boxes(last_boxes, last_track_ids)
            predictor.update_history(stats["count"])
            stats["forecast"] = _make_forecast(stats["count"])
            current_stats = stats

            last_detect_ts = now

        # 不要在此重复调用 _compute_stats_from_boxes：每帧多喂一次卡尔曼滤波会污染状态
        
        roi_vertices = []
        for zone_name in zone_manager.zones:
            verts = zone_manager.get_zone_vertices(zone_name)
            if verts:
                roi_vertices.append(verts)
        
        annotated_frame = detector.draw(
            frame, 
            last_boxes, 
            track_ids=last_track_ids,
            roi={"roi": _scale_roi_if_needed(frame, roi), "rois": roi_vertices, "exclude_rois": exclude_rois},
            dining_zone=dining_zone
        )

        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    if 'username' in session:
        if session['role'] == 'admin':
            return redirect(url_for('admin_panel'))
        return redirect(url_for('student_panel'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = db.validate_user(username, password)
        if user:
            session['username'] = user['username']
            session['role'] = user['role']
            if user['role'] == 'admin':
                return redirect(url_for('admin_panel'))
            return redirect(url_for('student_panel'))
        else:
            error = '用户名或密码无效'
            
    return render_template('login.html', error=error)

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/student')
def student_panel():
    if 'username' not in session or session['role'] != 'student':
        return redirect(url_for('login'))
    return render_template('student_panel.html', username=session['username'])

@app.route('/simulation')
def simulation_panel():
    # 增加离线仿真页面路由
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template('simulation.html', username=session['username'])

@app.route('/api/simulation_step')
def simulation_step():
    """离线仿真时间推移计算接口"""
    if 'username' not in session:
        return jsonify({"error": "Unauthorized"}), 401

    if not simulation_mode:
        return jsonify({
            "time": current_stats.get("time") or time.strftime('%H:%M:%S'),
            "count": current_stats.get("count", 0),
            "wait_time": current_stats.get("wait_time", 0),
            "advice": current_stats.get("advice", ""),
            "congestion": current_stats.get("congestion", "Unknown")
        })
    
    sim_time_str = request.args.get('time', '16:30')
    try:
        from datetime import datetime
        sim_time = datetime.strptime(sim_time_str, '%H:%M')
    except ValueError:
        sim_time = datetime.strptime('16:30', '%H:%M')
    
    # 根据时间模拟排队人数 (晚餐分批次放学：16:30, 17:20, 17:30，总人数500人，18:10上晚自习)
    h = sim_time.hour
    m = sim_time.minute
    t = h + m / 60.0
    
    import math
    import random
    
    # 我们用三个正态分布的叠加来模拟三个年级的放学流量
    # 假设每个年级大约有 160-170 人用餐，高峰宽度(方差)为 0.15小时(9分钟)
    
    # 批次1: 16:30放学，下课去食堂需要约8分钟，高峰在 16:38 (16.63)
    batch1_peak = 16.63
    # 批次2: 17:20放学，下课去食堂需要约8分钟，高峰在 17:28 (17.47)
    batch2_peak = 17.47
    # 批次3: 17:30放学，下课去食堂需要约8分钟，高峰在 17:38 (17.63)
    batch3_peak = 17.63
    
    # 计算当前时刻的理论排队人数（流入量积累与流出量的动态平衡）
    # 考虑到延迟：
    # 1. 16:38 第一波到达
    # 2. 17:28 和 17:38 产生两波相近的绝对高峰
    
    if 16.5 <= t <= 18.2:
        q1 = 45 * math.exp(-((t - batch1_peak)**2) / (2 * 0.15**2))
        q2 = 60 * math.exp(-((t - batch2_peak)**2) / (2 * 0.1**2))
        q3 = 65 * math.exp(-((t - batch3_peak)**2) / (2 * 0.1**2))
        
        # 加上基线和随机波动
        peak_queue = q1 + q2 + q3
        
        # 18:00 (18.0) 以后开始急剧下降，为了18:10前清空
        if t > 18.0:
            drop_factor = max(0, 1 - (t - 18.0) / 0.15) # 18:09降到0
            peak_queue *= drop_factor
            
        queue_length = max(0, int(peak_queue + random.uniform(-4, 4)))
    else:
        queue_length = max(0, int(random.uniform(0, 2)))

    # 使用给定的仿真时间进行预测
    wait_time = predictor.predict_wait_time_minutes(queue_length, current_time=sim_time)
    advice = predictor.get_scheduling_advice(queue_length, current_time=sim_time)
    # Using the new default thresholds
    congestion = predictor.get_congestion_level(queue_length)

    return jsonify({
        "time": sim_time.strftime('%H:%M'),
        "count": queue_length,
        "wait_time": wait_time,
        "advice": advice,
        "congestion": congestion
    })

@app.route('/admin')
def admin_panel():
    if 'username' not in session or session['role'] != 'admin':
        return redirect(url_for('login'))
    return render_template('admin_panel.html', username=session['username'], config=config)

@app.route('/video_feed')
def video_feed():
    # Only authenticated users can see the feed
    if 'username' not in session:
        return "Unauthorized", 401
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/video_meta')
def get_video_meta():
    if 'username' not in session:
        return jsonify({"error": "Unauthorized"}), 401
    return jsonify(_get_video_meta())

@app.route('/api/video_frame')
def get_video_frame():
    global current_stats
    if 'username' not in session:
        return jsonify({"error": "Unauthorized"}), 401

    meta = _get_video_meta()
    if not meta.get("is_file"):
        return jsonify({"error": "not_file_source"}), 400
    if meta.get("error"):
        return jsonify({"error": meta.get("error")}), 500

    try:
        idx = int(request.args.get('idx', 0))
    except ValueError:
        idx = 0

    frames = int(meta.get("frames") or 0)
    if frames <= 0:
        return jsonify({"error": "no_frames"}), 500

    idx = max(0, min(frames - 1, idx))

    normalized_source, is_file_source = _normalize_camera_source(camera_source)
    cap = cv2.VideoCapture(normalized_source)
    if not cap.isOpened():
        return jsonify({"error": "cannot_open"}), 500

    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return jsonify({"error": "read_failed"}), 500

    if detector is None:
        return jsonify({"error": "detector_unavailable"}), 500

    scaled_roi = _scale_roi_if_needed(frame, roi)
    detector.set_roi(scaled_roi)
    if camera_ref_height:
        sy = frame.shape[0] / float(camera_ref_height)
        detector.set_params(min_height=max(1, int(algo.get('min_height', 40) * sy)))

    raw_count, boxes, track_ids = detector.detect_queue(frame)
    stats = _compute_stats_from_boxes(boxes, track_ids)
    
    roi_vertices = []
    for zone_name in zone_manager.zones:
        verts = zone_manager.get_zone_vertices(zone_name)
        if verts:
            roi_vertices.append(verts)
    
    annotated = detector.draw(
        frame, 
        boxes, 
        track_ids=track_ids,
        roi={"roi": _scale_roi_if_needed(frame, roi), "rois": roi_vertices, "exclude_rois": exclude_rois},
        dining_zone=dining_zone
    )
    ret, buffer = cv2.imencode('.jpg', annotated)
    if not ret:
        return jsonify({"error": "encode_failed"}), 500

    predictor.update_history(stats["count"])
    stats["forecast"] = _make_forecast(stats["count"])
    current_stats = stats

    logical_fps = float(meta.get("logical_fps") or 1.0)
    time_sec = idx / logical_fps if logical_fps > 0 else idx

    return jsonify({
        "idx": idx,
        "time_sec": time_sec,
        "stats": stats,
        "image_b64": base64.b64encode(buffer.tobytes()).decode('ascii')
    })

@app.route('/api/roi_config', methods=['GET', 'POST'])
def roi_config():
    if 'username' not in session or session.get('role') != 'admin':
        return jsonify({"error": "Unauthorized"}), 401

    if request.method == 'GET':
        return jsonify({
            "roi": roi,
            "queues": queue_defs,
            "exclude_rois": exclude_rois,
            "dining_zone": dining_zone,
            "base_width": camera_ref_width,
            "base_height": camera_ref_height
        })

    payload = request.json or {}
    new_roi = payload.get("roi", roi)
    new_queues = payload.get("queues", queue_defs)
    new_exclude = payload.get("exclude_rois", exclude_rois)
    new_dining = payload.get("dining_zone", dining_zone)

    try:
        import yaml
        with open(config_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f) or {}
        data["roi"] = new_roi
        data["queues"] = new_queues
        data["exclude_rois"] = new_exclude
        data["dining_zone"] = new_dining
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
        _apply_loaded_config(load_config())
        return jsonify({"status": "ok"})
    except Exception as e:
        return jsonify({"error": "save_failed", "detail": str(e)}), 500

@app.route('/api/stats')
def get_stats():
    if 'username' not in session:
        return jsonify({"error": "Unauthorized"}), 401
    return jsonify(current_stats)

@app.route('/api/logs')
def get_logs():
    if 'username' not in session or session['role'] != 'admin':
        return jsonify({"error": "Unauthorized"}), 401
    
    # Try to read the last few lines of the log file
    log_file = 'logs/app.log' # Assuming setup_logger uses this or we can capture from log handler
    if os.path.exists(log_file):
        with open(log_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            return jsonify({"logs": lines[-50:]}) # Return last 50 lines
    
    return jsonify({"logs": ["No logs found on disk. Viewing runtime logs might require different setup."]})

# --- Team Data Input APIs ---

@app.route('/api/input/entry_flow', methods=['POST'])
def input_entry_flow():
    """Lu Yuan's Data: Q (Entry Flow)"""
    if 'username' not in session or session['role'] != 'admin':
        return jsonify({"error": "Unauthorized"}), 401
    
    data = request.json
    db.add_entry_flow(data.get('day'), data.get('interval'), data.get('count'))
    return jsonify({"status": "success"})

@app.route('/api/input/window_event', methods=['POST'])
def input_window_event():
    """Ren Yiwen's Data: Pot Boiling"""
    if 'username' not in session or session['role'] != 'admin':
        return jsonify({"error": "Unauthorized"}), 401
    
    data = request.json
    db.add_window_event(data.get('window_id'), data.get('type'), data.get('time'))
    
    # 窗口事件进入融合层：开窗/关窗/沸腾会改变有效服务容量
    fusion_filter.add_window_event(data.get('window_id'), data.get('type'))
    return jsonify({"status": "success"})

@app.route('/api/input/ratio', methods=['POST'])
def input_ratio():
    """Xi Zhenting's Data: Population Ratio p"""
    if 'username' not in session or session['role'] != 'admin':
        return jsonify({"error": "Unauthorized"}), 401
    
    data = request.json
    db.add_population_ratio(data.get('time'), data.get('ratio'))
    return jsonify({"status": "success"})


if __name__ == '__main__':
    port = 5051
    logger.info(f"Starting server at http://localhost:{port}")
    app.run(host='0.0.0.0', port=port, debug=True)
