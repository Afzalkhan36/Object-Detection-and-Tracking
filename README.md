# 🚦 AI-Powered Real-Time Traffic Monitoring System

An AI-powered Computer Vision project that performs **Real-Time Object Detection, Multi-Object Tracking, Vehicle Counting, Speed Estimation, and Processed Video Saving** using **YOLOv8, DeepSORT, and OpenCV**.

This project is designed to analyze traffic videos and provide real-time traffic analytics.

---

# 📌 Features

✅ Real-Time Object Detection using YOLOv8

✅ Multi-Object Tracking using DeepSORT

✅ Vehicle Counting using Virtual Line Crossing

✅ Vehicle Speed Estimation (Pixel per Second)

✅ Traffic Analytics Dashboard

✅ Processed Video Saving

✅ Supports Cars, Buses, Trucks and Motorcycles

---

# 🖼️ Project Demo

### Input Video

Traffic video is processed frame by frame.

### Output

The output video contains:

- Object Detection
- Tracking IDs
- Vehicle Counting
- Speed Estimation
- Traffic Analytics Dashboard
- Output Video Saving

> Screenshots and demo video will be added soon.

---

# 🛠️ Technologies Used

- Python
- OpenCV
- YOLOv8 (Ultralytics)
- DeepSORT
- NumPy

---

# 📂 Project Structure

```
Object Detection and Tracking/
│
├── model/
│   └── yolov8n.pt
│
├── output/
│   └── result.mp4
│
├── tracker/
│   ├── counter.py
│   └── speed.py
│
├── videos/
│   └── traffic.mp4
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

# ⚙️ Installation

## Clone Repository

```bash
git clone git@github-afzal:Afzalkhan36/Object-Detection-and-Tracking.git
```

Move into project folder

```bash
cd Object-Detection-and-Tracking
```

Create Virtual Environment

```bash
python -m venv venv
```

Activate Virtual Environment

### Windows

```bash
venv\Scripts\activate
```

Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Run Project

```bash
python app.py
```

---

# 🚗 Vehicle Classes

Currently supported vehicle classes:

- Car
- Bus
- Truck
- Motorcycle

---

# 📊 Current Modules

| Module | Status |
|----------|---------|
| YOLOv8 Object Detection | ✅ Completed |
| DeepSORT Tracking | ✅ Completed |
| Vehicle Counting | ✅ Completed |
| Speed Estimation | ✅ Completed |
| Output Video Saving | ✅ Completed |

---

# 📈 Future Improvements

The following features will be added in future versions:

- React Frontend
- FastAPI Backend
- Video Upload
- Live Camera Support
- Number Plate Detection
- OCR
- Lane Detection
- Traffic Density Analysis
- Wrong Way Detection
- Overspeed Detection
- Database Integration
- Analytics Dashboard
- REST APIs

---

# 👨‍💻 Author

**Afzal Khan**

GitHub:

https://github.com/Afzalkhan36

---

# ⭐ Support

If you like this project, please give it a ⭐ on GitHub.
