import cv2
from ultralytics import YOLO

# 1. Initialize the YOLOv8 Nano model (pretrained on COCO dataset)
model = YOLO("yolov8n.pt")

# 2. Open the video source
video_path = "videos/traffic.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print(f"Error: Could not open video file '{video_path}'. Please check the path.")
    exit()

# Get class names mapping from the YOLO model
class_names = model.names

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Video frame stream ended or cannot be read.")
        break

    # 3. Perform object detection on the current frame using YOLOv8
    # Using stream=True for memory-efficient generator processing on video streams
    results = model(frame)

    # 4. Extract boxes and draw bounding boxes and labels on the frame
    for r in results:
        boxes = r.boxes
        for box in boxes:
            # Extract coordinates (x1, y1: top-left, x2, y2: bottom-right)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # Extract confidence and class name
            confidence = float(box.conf[0])

            if confidence < 0.5:
                continue

            class_id = int(box.cls[0])
            label = class_names[class_id]

            # Choose a vibrant green color for bounding boxes
            box_color = (0, 255, 0)
            
            # Draw bounding box rectangle
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
            
            # Format label text
            text = f"{label} {confidence:.2f}"
            
            # Put label text above the bounding box
            cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

    # 5. Display the frame with bounding boxes
    cv2.imshow("Object Detection and Tracking", frame)

    # 6. Exit loop if user presses 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 7. Release resources
cap.release()
cv2.destroyAllWindows()