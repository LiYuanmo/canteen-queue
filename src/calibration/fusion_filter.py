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
    def __init__(self):
        self.kalman_filter = KalmanFilter()
        self.history = []
        self.history_window = 10
        self.event_adjustment = 0
        self.last_event_time = 0
    
    def add_measurement(self, ai_count, entry_flow=None, timestamp=None):
        if timestamp is None:
            timestamp = time.time()
        
        self.history.append(ai_count)
        if len(self.history) > self.history_window:
            self.history.pop(0)
        
        history_mean = np.mean(self.history) if self.history else ai_count
        
        adjusted_measurement = ai_count + self.event_adjustment
        
        if entry_flow is not None:
            flow_contribution = entry_flow * 0.3
            adjusted_measurement = adjusted_measurement * 0.7 + flow_contribution
        
        self.kalman_filter.predict()
        fused_count = self.kalman_filter.update(adjusted_measurement)
        
        time_since_event = timestamp - self.last_event_time
        if time_since_event > 300:
            self.event_adjustment = 0
        
        return max(0, int(round(fused_count)))
    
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