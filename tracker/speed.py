import cv2
import math

class SpeedEstimator:
    """
    A class to estimate vehicle speeds in pixels per second (px/s)
    using only pixel movement and video FPS, without using any system clock.
    """

    def __init__(self, fps=30, window_size=10):
        """
        Initializes the SpeedEstimator.

        Args:
            fps (int): Frame rate of the video. Default is 30.
            window_size (int): Moving average window size for smoothing. Default is 10.
        """
        self.fps = fps
        self.window_size = window_size
        self.track_positions = {}   # Maps track_id to last center position (cx, cy)
        self.track_speeds = {}      # Maps track_id to last calculated smoothed speed (float)
        self.speed_histories = {}   # Maps track_id to a list of raw speeds for moving average

    def update(self, track_id, bounding_box):
        """
        Updates tracking history and estimates speed based on frame-to-frame movement.

        Args:
            track_id (str/int): Unique identifier of the tracked object.
            bounding_box (list/tuple): Bounding box coordinates [x1, y1, x2, y2].
        """
        # Calculate bounding box center
        x1, y1, x2, y2 = bounding_box
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # If it's the first time we see this track, register it and set speed to 0
        if track_id not in self.track_positions:
            self.track_positions[track_id] = (cx, cy)
            self.track_speeds[track_id] = 0.0
            self.speed_histories[track_id] = []
            return

        # Retrieve previous position
        prev_cx, prev_cy = self.track_positions[track_id]

        # Calculate Euclidean pixel distance moved
        pixel_distance = math.sqrt((cx - prev_cx) ** 2 + (cy - prev_cy) ** 2)

        # Ignore very small movements (camera shake / body movement)
        if pixel_distance < 5:
            raw_speed = 0
        else:
            raw_speed = pixel_distance * self.fps

        # Add to history and maintain moving average window size
        self.speed_histories[track_id].append(raw_speed)
        if len(self.speed_histories[track_id]) > self.window_size:
            self.speed_histories[track_id].pop(0)

        # Compute smoothed speed
        smoothed_speed = sum(self.speed_histories[track_id]) / len(self.speed_histories[track_id])
        self.track_speeds[track_id] = smoothed_speed

        # Update position for the next frame
        self.track_positions[track_id] = (cx, cy)

    def draw_speed(self, frame, track_id, bounding_box):
        """
        Draws the estimated speed value below the vehicle's bounding box.

        Args:
            frame (numpy.ndarray): Current frame to draw on.
            track_id (str/int): Unique tracking ID.
            bounding_box (list/tuple): Coordinates [x1, y1, x2, y2].
        """
        x1, y1, x2, y2 = bounding_box
        speed = self.track_speeds.get(track_id, 0.0)

        # Format speed text
        text = f"Speed: {speed:.0f} px/s"

        # Draw green text below the bottom of the bounding box
        text_pos = (x1, y2 + 20)
        cv2.putText(
            frame,
            text,
            text_pos,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

    def reset(self):
        """
        Resets speed calculations and tracking history.
        """
        self.track_positions.clear()
        self.track_speeds.clear()
        self.speed_histories.clear()