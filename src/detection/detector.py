from ultralytics import YOLO
import cv2
import numpy as np

class QueueDetector:
    def __init__(self, model_path="models/weights/yolov8n.pt", roi=None, conf_threshold=0.25, imgsz=1280, min_aspect_ratio=0.5, max_aspect_ratio=5.0, min_height=15, use_tracking=True):
        self.model = YOLO(model_path)
        self.roi = roi
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.person_class_id = 0
        self.iou_threshold = 0.85
        
        self.min_aspect_ratio = min_aspect_ratio
        self.max_aspect_ratio = max_aspect_ratio
        self.min_height = min_height
        
        self.use_tracking = use_tracking
        self.track_history = {}
        
    def set_roi(self, new_roi):
        self.roi = new_roi

    def set_params(self, conf_threshold=None, imgsz=None, min_aspect_ratio=None, max_aspect_ratio=None, min_height=None):
        if conf_threshold is not None:
            self.conf_threshold = conf_threshold
        if imgsz is not None:
            self.imgsz = imgsz
        if min_aspect_ratio is not None:
            self.min_aspect_ratio = min_aspect_ratio
        if max_aspect_ratio is not None:
            self.max_aspect_ratio = max_aspect_ratio
        if min_height is not None:
            self.min_height = min_height

    def is_valid_queue_person(self, box_w, box_h):
        if box_h < self.min_height:
            return False
            
        aspect_ratio = box_h / max(1, box_w)
        if aspect_ratio < self.min_aspect_ratio or aspect_ratio > self.max_aspect_ratio:
            return False
            
        return True

    def detect_queue(self, frame):
        if self.roi:
            x1, y1, x2, y2 = self.roi
            h, w = frame.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            detect_frame = frame[y1:y2, x1:x2]
        else:
            detect_frame = frame

        predict_kwargs = {
            "conf": self.conf_threshold, 
            "classes": [self.person_class_id], 
            "verbose": False, 
            "iou": self.iou_threshold
        }
        if self.imgsz:
            predict_kwargs["imgsz"] = self.imgsz

        boxes_out = []
        track_ids = []

        if self.use_tracking:
            results = self.model.track(detect_frame, tracker="bytetrack.yaml", **predict_kwargs)
            
            for r in results:
                if hasattr(r, 'boxes') and r.boxes is not None:
                    boxes = r.boxes
                    
                    offset_x = self.roi[0] if self.roi else 0
                    offset_y = self.roi[1] if self.roi else 0
                    
                    for box in boxes:
                        if box.id is not None:
                            b = box.xyxy[0].cpu().numpy()
                            x1, y1, x2, y2 = int(b[0] + offset_x), int(b[1] + offset_y), int(b[2] + offset_x), int(b[3] + offset_y)
                            box_w = x2 - x1
                            box_h = y2 - y1
                            
                            if self.is_valid_queue_person(box_w, box_h):
                                boxes_out.append((x1, y1, x2, y2))
                                track_ids.append(int(box.id[0].cpu().numpy()))
        else:
            results = self.model.predict(detect_frame, **predict_kwargs)
            
            for r in results:
                boxes = r.boxes
                
                offset_x = self.roi[0] if self.roi else 0
                offset_y = self.roi[1] if self.roi else 0
                
                for box in boxes:
                    b = box.xyxy[0].cpu().numpy()
                    x1, y1, x2, y2 = int(b[0] + offset_x), int(b[1] + offset_y), int(b[2] + offset_x), int(b[3] + offset_y)
                    box_w = x2 - x1
                    box_h = y2 - y1
                    
                    if self.is_valid_queue_person(box_w, box_h):
                        boxes_out.append((x1, y1, x2, y2))
                        track_ids.append(None)

        return len(boxes_out), boxes_out, track_ids

    def draw(self, frame, boxes, track_ids=None, roi=None, dining_zone=None):
        roi_to_draw = roi if roi is not None else self.roi
        out = frame.copy()
        rois = None
        exclude_rois = None
        
        if isinstance(roi_to_draw, dict):
            rois = roi_to_draw.get("rois")
            exclude_rois = roi_to_draw.get("exclude_rois")
            roi_to_draw = roi_to_draw.get("roi")

        for i, (x1, y1, x2, y2) in enumerate(boxes or []):
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            if track_ids and track_ids[i] is not None:
                cv2.putText(out, f"ID:{track_ids[i]}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        if roi_to_draw:
            cv2.rectangle(out, (roi_to_draw[0], roi_to_draw[1]), (roi_to_draw[2], roi_to_draw[3]), (255, 0, 0), 2)

        for r in rois or []:
            if not r:
                continue
            self.draw_polygon(out, r, (0, 255, 0), 2)

        if dining_zone is not None and dining_zone:
            self.draw_polygon(out, dining_zone, (0, 255, 255), 2)

        for r in exclude_rois or []:
            if not r:
                continue
            cv2.rectangle(out, (r[0], r[1]), (r[2], r[3]), (0, 0, 255), 2)

        return out

    def draw_polygon(self, img, vertices, color, thickness=2):
        """绘制多边形"""
        pts = np.array(vertices, np.int32)
        pts = pts.reshape((-1, 1, 2))
        cv2.polylines(img, [pts], isClosed=True, color=color, thickness=thickness)

    def draw_dashed_rect(self, img, pt1, pt2, color, thickness=1, dash_length=10):
        x1, y1 = pt1
        x2, y2 = pt2
        
        self.draw_dashed_line(img, (x1, y1), (x2, y1), color, thickness, dash_length)
        self.draw_dashed_line(img, (x2, y1), (x2, y2), color, thickness, dash_length)
        self.draw_dashed_line(img, (x2, y2), (x1, y2), color, thickness, dash_length)
        self.draw_dashed_line(img, (x1, y2), (x1, y1), color, thickness, dash_length)

    def draw_dashed_line(self, img, pt1, pt2, color, thickness=1, dash_length=10):
        x1, y1 = pt1
        x2, y2 = pt2
        
        dx = x2 - x1
        dy = y2 - y1
        length = np.sqrt(dx * dx + dy * dy)
        
        if length == 0:
            return
            
        num_dashes = int(length / (dash_length * 2))
        if num_dashes == 0:
            num_dashes = 1
            
        for i in range(num_dashes):
            start_ratio = (i * 2) / (num_dashes * 2)
            end_ratio = (i * 2 + 1) / (num_dashes * 2)
            
            sx = int(x1 + dx * start_ratio)
            sy = int(y1 + dy * start_ratio)
            ex = int(x1 + dx * end_ratio)
            ey = int(y1 + dy * end_ratio)
            
            cv2.line(img, (sx, sy), (ex, ey), color, thickness)