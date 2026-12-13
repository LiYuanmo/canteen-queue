import time

import numpy as np


class KalmanFilter:
    def __init__(self, initial_state=0, initial_covariance=1.0, process_noise=0.1, measurement_noise=1.0):
        self.x = initial_state
        self.P = initial_covariance
        self.Q = process_noise
        self.R = measurement_noise

    def predict(self):
        self.P += self.Q

    def update(self, measurement):
        K = self.P / (self.P + self.R)
        self.x = self.x + K * (measurement - self.x)
        self.P = (1 - K) * self.P
        return self.x


class DataFusionFilter:
    def __init__(self, history_window=10, entry_flow_weight=0.3, event_ttl_seconds=300):
        self.kalman_filter = KalmanFilter()
        self.history = []
        self.history_window = history_window
        self.entry_flow_weight = entry_flow_weight
        self.event_ttl_seconds = event_ttl_seconds
        self.event_adjustment = 0
        self.last_event_time = 0

    def add_measurement(self, ai_count, entry_flow=None, timestamp=None):
        if timestamp is None:
            timestamp = time.time()

        self.history.append(ai_count)
        if len(self.history) > self.history_window:
            self.history.pop(0)

        adjusted = ai_count + self.event_adjustment

        if entry_flow is not None:
            w = self.entry_flow_weight
            adjusted = adjusted * (1.0 - w) + entry_flow * w

        # 事件修正仅在确实触发过事件后，超过 TTL 才清零
        if self.last_event_time and timestamp - self.last_event_time > self.event_ttl_seconds:
            self.event_adjustment = 0
            self.last_event_time = 0

        self.kalman_filter.predict()
        fused = self.kalman_filter.update(adjusted)
        return max(0, int(round(fused)))

    def add_window_event(self, window_id, event_type, timestamp=None):
        if timestamp is None:
            timestamp = time.time()

        self.last_event_time = timestamp

        if event_type == 'boiling':
            self.event_adjustment -= 2
        elif event_type == 'open':
            self.event_adjustment -= 1
        elif event_type == 'close':
            self.event_adjustment += 1

    def get_smoothed_count(self):
        if self.history:
            return int(round(np.mean(self.history)))
        return 0
