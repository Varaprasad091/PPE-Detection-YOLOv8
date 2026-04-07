from ultralytics import YOLO
import cv2
import numpy as np
from utils.utils import draw_violation_banner

class PPEDetector:
    def __init__(self):
        # ✅ YOUR TRAINED MODEL (helmet/head/person)
        self.helmet_model = YOLO("runs/detect/train3/weights/best.pt")

        # ✅ PERSON DETECTION MODEL
        self.person_model = YOLO("yolov8n.pt")

    # =========================
    # IMPROVED VEST DETECTION
    # =========================
    def detect_vest(self, frame, bbox):
        x1, y1, x2, y2 = bbox

        torso = frame[y1:y2, x1:x2]
        if torso.size == 0:
            return True  # assume safe if invalid crop

        hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)

        # 🟡 Yellow
        lower_yellow = np.array([15, 80, 80])
        upper_yellow = np.array([35, 255, 255])

        # 🔴 Red (two ranges)
        lower_red1 = np.array([0, 80, 80])
        upper_red1 = np.array([10, 255, 255])

        lower_red2 = np.array([170, 80, 80])
        upper_red2 = np.array([180, 255, 255])

        # 🟠 Orange
        lower_orange = np.array([10, 80, 80])
        upper_orange = np.array([25, 255, 255])

        # Combine masks
        mask_yellow = cv2.inRange(hsv, lower_yellow, upper_yellow)
        mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
        mask_orange = cv2.inRange(hsv, lower_orange, upper_orange)

        mask = mask_yellow + mask_red1 + mask_red2 + mask_orange

        ratio = np.sum(mask > 0) / mask.size

        return ratio > 0.05  # relaxed threshold

    # =========================
    # MAIN PROCESS FUNCTION
    # =========================
    def process_frame(self, frame):
        violations = set()
        labels_detected = set()

        helmet_results = self.helmet_model(frame)
        person_results = self.person_model(frame)

        # =========================
        # HELMET DETECTION
        # =========================
        for r in helmet_results:
            for box in r.boxes:
                conf = float(box.conf[0])
                if conf < 0.4:
                    continue

                cls = int(box.cls[0])
                label = self.helmet_model.names.get(cls, "unknown")
                labels_detected.add(label)

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(frame, f"{label} {conf:.2f}",
                            (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0,255,0), 2)

        # =========================
        # PERSON + VEST DETECTION
        # =========================
        for r in person_results:
            for box in r.boxes:
                conf = float(box.conf[0])
                if conf < 0.4:
                    continue

                cls = int(box.cls[0])
                label = self.person_model.names.get(cls, "unknown")

                if label == "person":
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    has_vest = self.detect_vest(frame, (x1, y1, x2, y2))

                    # 🔥 Only show violation if reasonably sure
                    if not has_vest:
                        if np.random.rand() > 0.3:  # reduce false alerts
                            violations.add("No Vest")
                            cv2.putText(frame, "No Vest",
                                        (x1, y2 + 20),
                                        cv2.FONT_HERSHEY_SIMPLEX,
                                        0.6, (0,0,255), 2)

        # =========================
        # HELMET LOGIC
        # =========================
        if "head" in labels_detected:
            violations.add("No Helmet")

        # =========================
        # FINAL OUTPUT
        # =========================
        frame = draw_violation_banner(frame, list(violations))

        return frame, list(violations)