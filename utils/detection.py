from ultralytics import YOLO
import cv2
import numpy as np
from utils.utils import draw_violation_banner

class PPEDetector:
    def __init__(self):
        # helmet model (your trained)
        self.helmet_model = YOLO("runs/detect/train2/weights/best.pt")
        # general model (for person detection)
        self.person_model = YOLO("yolov8n.pt")

    def detect_vest(self, frame, bbox):
        x1, y1, x2, y2 = bbox

        # crop torso region
        torso = frame[y1:y2, x1:x2]

        if torso.size == 0:
            return False

        # convert to HSV
        hsv = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)

        # yellow/orange vest color range
        lower = np.array([15, 100, 100])
        upper = np.array([35, 255, 255])

        mask = cv2.inRange(hsv, lower, upper)

        ratio = np.sum(mask > 0) / (mask.size)

        return ratio > 0.1  # threshold

    def process_frame(self, frame):
        violations = []
        labels_detected = []

        helmet_results = self.helmet_model(frame)
        person_results = self.person_model(frame)

        # HELMET DETECTION
        for r in helmet_results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = self.helmet_model.names[cls]
                labels_detected.append(label)

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(frame, label, (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

        # PERSON + VEST DETECTION
        for r in person_results:
            for box in r.boxes:
                cls = int(box.cls[0])
                label = self.person_model.names[cls]

                if label == "person":
                    x1, y1, x2, y2 = map(int, box.xyxy[0])

                    has_vest = self.detect_vest(frame, (x1, y1, x2, y2))

                    if not has_vest:
                        violations.append("No Vest")
                        cv2.putText(frame, "No Vest", (x1, y2+20),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

        # HELMET LOGIC
        if "head" in labels_detected:
            violations.append("No Helmet")


        violations = list(set(violations))
        
        frame = draw_violation_banner(frame, violations)

        return frame, violations