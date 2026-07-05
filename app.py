import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from tracker.counter import VehicleCounter
from tracker.speed import SpeedEstimator

# Load YOLOv8 Model
model = YOLO("model/yolov8n.pt")

# Initialize DeepSORT Tracker
tracker = DeepSort(
    max_age=30,
    n_init=3,
    nms_max_overlap=1.0,
    max_cosine_distance=0.2
)

counter = VehicleCounter(line_y=220)

speed_estimator = SpeedEstimator(fps=30)

# Open Video
video_path = "videos/traffic.mp4"
cap = cv2.VideoCapture(video_path)

# Output Video Writer
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')

out = cv2.VideoWriter(
    "output/result.mp4",
    fourcc,
    fps,
    (640, 360)
)

if not cap.isOpened():
    print(f"Error: Could not open video file '{video_path}'")
    exit()

# YOLO Class Names
class_names = model.names

# Only track traffic-related objects
traffic_classes = [
    "person",
    "car",
    "motorcycle",
    "bus",
    "truck"
]

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        print("Video Finished")
        break

    # Run YOLO Detection
    frame = cv2.resize(frame, (640, 360))

    results = model(frame, imgsz=416, verbose=False)

    # Store detections for DeepSORT
    detections = []

    for result in results:

        for box in result.boxes:

            confidence = float(box.conf[0])

            # Ignore low confidence detections
            if confidence < 0.5:
                continue

            class_id = int(box.cls[0])
            label = class_names[class_id]

            # Ignore non-traffic objects
            if label not in traffic_classes:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            width = x2 - x1
            height = y2 - y1

            detections.append(
                ([x1, y1, width, height], confidence, label)
            )

    # DeepSORT Tracking
    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:

        if not track.is_confirmed():
            continue

        track_id = track.track_id

        x1, y1, x2, y2 = map(int, track.to_ltrb())

        label = track.det_class

        color = (0, 255, 0)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        text = f"{label} ID {track_id}"

        cv2.putText(
            frame,
            text,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

        counter.update(track_id, label, [x1, y1, x2, y2])

        speed_estimator.update(track_id, [x1, y1, x2, y2])

        speed_estimator.draw_speed(frame, track_id, [x1, y1, x2, y2])

    counter.draw_counter(frame)

    out.write(frame)

    cv2.imshow("Object Detection and Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()