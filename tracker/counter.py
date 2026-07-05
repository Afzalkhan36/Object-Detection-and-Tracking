import cv2

class VehicleCounter:
    """
    A class to handle real-time vehicle counting based on line crossing logic
    using DeepSORT Tracking IDs.
    """

    def __init__(self, line_y=220):
        """
        Initializes the VehicleCounter.

        Args:
            line_y (int): Y-coordinate of the horizontal crossing line. Default is 220.
        """
        self.line_y = line_y
        self.counted_ids = set()
        self.track_positions = {}  # Store previous y-coordinate {track_id: last_y}
        self.counts = {
            "car": 0,
            "bus": 0,
            "truck": 0,
            "motorcycle": 0
        }
        self.allowed_classes = list(self.counts.keys())
        self.total_count = 0

    def check_crossing(self, prev_y, curr_y):
        """
        Checks if a vehicle has crossed the horizontal line.

        Args:
            prev_y (int): Previous Y-coordinate of the vehicle center.
            curr_y (int): Current Y-coordinate of the vehicle center.

        Returns:
            bool: True if the vehicle crossed the line, False otherwise.
        """
        return (prev_y <= self.line_y < curr_y) or (curr_y <= self.line_y < prev_y)

    def update(self, track_id, label, bbox):
        """
        Updates the vehicle tracking positions and increments class counts upon crossing.

        Args:
            track_id (str/int): Unique identifier from DeepSORT.
            label (str): Class label of the object.
            bbox (list/tuple): Bounding box coordinates in [x1, y1, x2, y2] format.
        """
        # Filter out non-vehicle classes
        if label not in self.allowed_classes:
            return

        # Calculate bounding box center Y-coordinate
        x1, y1, x2, y2 = bbox
        cy = (y1 + y2) // 2

        # If we have tracked this object in a previous frame
        if track_id in self.track_positions:
            prev_cy = self.track_positions[track_id]

            # Check if it crossed the line
            if self.check_crossing(prev_cy, cy):
                # Ensure the vehicle is only counted once
                if track_id not in self.counted_ids:
                    self.counted_ids.add(track_id)
                    self.counts[label] += 1
                    self.total_count += 1

        # Update the vehicle's last known position
        self.track_positions[track_id] = cy

    def draw_counter(self, frame):
        """
        Draws the horizontal crossing line and the vehicle count dashboard on the frame.

        Args:
            frame (numpy.ndarray): The current video frame.
        """
        width = frame.shape[1]

        # Draw the crossing line (Red line) - starting from x=260 to avoid overlap with dashboard
        cv2.line(frame, (260, self.line_y), (width, self.line_y), (0, 0, 255), 2)
        cv2.putText(
            frame, 
            "Crossing Line", 
            (270, self.line_y - 8), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.45, 
            (0, 0, 255), 
            1, 
            cv2.LINE_AA
        )

        # Draw dark semi-transparent background for counts dashboard (x: 10 to 250, y: 10 to 180)
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (250, 180), (18, 18, 18), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        # Draw border and vertical neon accent line on the left edge
        cv2.rectangle(frame, (10, 10), (250, 180), (60, 60, 60), 1)
        cv2.rectangle(frame, (10, 10), (15, 180), (0, 165, 255), -1) # Orange accent bar

        # Draw dashboard Title
        cv2.putText(
            frame, 
            "TRAFFIC ANALYTICS", 
            (25, 30), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.5, 
            (255, 255, 255), 
            2, 
            cv2.LINE_AA
        )
        # Title separator line
        cv2.line(frame, (20, 38), (240, 38), (80, 80, 80), 1)

        # Draw Total Vehicles metric with highlighted color
        cv2.putText(
            frame, 
            f"Total Vehicles: {self.total_count}", 
            (25, 58), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.45, 
            (0, 255, 0), 
            2, 
            cv2.LINE_AA
        )

        # Define class stats drawing config (label, count_key, color, y_pos)
        stats = [
            ("Cars", "car", (255, 150, 0), 83),           # Cyan
            ("Buses", "bus", (0, 200, 255), 108),         # Amber
            ("Trucks", "truck", (180, 105, 255), 133),     # Purple
            ("Motorcycles", "motorcycle", (0, 255, 255), 158) # Yellow
        ]

        # Draw each vehicle class stat with a color-coded legend square
        for label_text, count_key, color, y_pos in stats:
            # Color indicator square
            cv2.rectangle(frame, (25, y_pos - 8), (33, y_pos), color, -1)
            # Metric text
            text = f"{label_text}: {self.counts[count_key]}"
            cv2.putText(
                frame, 
                text, 
                (42, y_pos), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.45, 
                (240, 240, 240), 
                1, 
                cv2.LINE_AA
            )

    def reset(self):
        """
        Resets the tracker counts and history.
        """
        self.counted_ids.clear()
        self.track_positions.clear()
        self.total_count = 0
        for key in self.counts:
            self.counts[key] = 0