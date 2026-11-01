import math
from datetime import datetime

class WaitTimePredictor:
    def __init__(self, avg_service_time_seconds=45, open_windows=1):
        self.avg_service_time = avg_service_time_seconds
        self.open_windows = open_windows
        self.mu = 1.0 / avg_service_time_seconds if avg_service_time_seconds else 0
        self.history = []
        self.last_time = None
        self.event_adjustments = {}
    
    def predict_wait_time_minutes(self, count, current_time=None):
        if count <= 0 or self.open_windows <= 0:
            return 0
        
        arrival_rate = self._estimate_arrival_rate(count, current_time)
        service_rate = self.mu * self.open_windows
        
        adjusted_service_rate = service_rate
        for adj in self.event_adjustments.values():
            adjusted_service_rate *= (1 + adj)
        
        if arrival_rate >= adjusted_service_rate:
            return float('inf')
        
        rho = arrival_rate / adjusted_service_rate
        
        p0 = self._calculate_p0(count, rho)
        lq = self._calculate_lq(count, rho, p0)
        
        wait_time_seconds = lq / arrival_rate + (1 / (self.mu * self.open_windows))
        return max(0, round(wait_time_seconds / 60, 1))
    
    def _estimate_arrival_rate(self, count, current_time):
        if len(self.history) < 2:
            return count / 5.0
        
        rate = count / 5.0
        
        if current_time:
            hour = current_time.hour + current_time.minute / 60.0
            if 11.5 <= hour <= 13.0 or 17.0 <= hour <= 18.5:
                rate *= 1.5
        
        return rate
    
    def _calculate_p0(self, count, rho):
        if rho >= 1:
            return 0
        
        sum_terms = sum([(count ** n) / math.factorial(n) for n in range(self.open_windows)])
        last_term = (count ** self.open_windows) / (math.factorial(self.open_windows) * (1 - rho))
        
        return 1 / (sum_terms + last_term)
    
    def _calculate_lq(self, count, rho, p0):
        if rho >= 1:
            return float('inf')
        
        numerator = (count ** self.open_windows) * rho * p0
        denominator = math.factorial(self.open_windows) * ((1 - rho) ** 2)
        
        return numerator / denominator
    
    def get_congestion_level(self, count):
        if count < 5:
            return "畅通"
        elif count < 10:
            return "中等"
        elif count < 20:
            return "拥挤"
        else:
            return "严重拥挤"
    
    def get_scheduling_advice(self, count, current_time=None):
        if count < 5:
            return "当前排队人数较少，建议正常就餐"
        elif count < 10:
            return "当前排队人数中等，可考虑错峰"
        elif count < 20:
            return "当前排队人数较多，建议稍后再来"
        else:
            return "当前严重拥挤，请避开高峰时段"
    
    def update_history(self, count):
        self.history.append(count)
        if len(self.history) > 60:
            self.history.pop(0)
    
    def get_smoothed_count(self):
        if len(self.history) < 3:
            return self.history[-1] if self.history else 0
        return int(round(sum(self.history[-5:]) / 5))
    
    def add_event_adjustment(self, window_id, adjustment):
        self.event_adjustments[window_id] = adjustment
    
    def clear_event_adjustments(self):
        self.event_adjustments.clear()