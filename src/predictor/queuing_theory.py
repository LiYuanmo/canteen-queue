"""M/M/c 排队论等待时间预测。

量纲约定（全文件统一，改任何一行前先核对）：
    count             人
    avg_service_time  秒/人
    mu                人/分钟（单窗口服务率）
    capacity          人/分钟（组级服务容量 = c × mu）
    wait              分钟

主估计用服务饱和时的 Little 定律：W = Q / capacity
    单位校验：人 ÷ (人/分钟) = 分钟 ✓
    物理含义：队里 Q 个人，c 个窗口每分钟共出 capacity 人，排空需要的分钟数。
    该式在 Q>0 时恒有定义，不会出现 inf。

M/M/c 解析解只在外部能提供实测到达率时使用（predict_wait_time_mmc），
用于刻画低负载时的随机波动；ρ≥1 返回 None 表示过载，不返回 inf。
"""

import math


class WaitTimePredictor:
    def __init__(self, avg_service_time_seconds=45, open_windows=1):
        if not avg_service_time_seconds or avg_service_time_seconds <= 0:
            raise ValueError("avg_service_time_seconds 必须为正数（秒/人）")
        self.avg_service_time = float(avg_service_time_seconds)
        self.open_windows = max(1, int(open_windows))
        self.mu = 60.0 / self.avg_service_time
        self.history = []
        self.event_adjustments = {}

    # ---------------- 参数维护 ----------------

    def set_service_time(self, avg_service_time_seconds):
        """设置平均服务时间（秒/人），同步换算 mu（人/分钟）。"""
        if not avg_service_time_seconds or avg_service_time_seconds <= 0:
            raise ValueError("avg_service_time_seconds 必须为正数（秒/人）")
        self.avg_service_time = float(avg_service_time_seconds)
        self.mu = 60.0 / self.avg_service_time

    def set_open_windows(self, num_windows):
        self.open_windows = max(1, int(num_windows))

    @property
    def capacity(self):
        """组级服务容量（人/分钟），已叠加窗口事件修正。"""
        cap = self.open_windows * self.mu
        for adj in self.event_adjustments.values():
            cap *= (1 + adj)
        return max(cap, 0.0)

    # ---------------- 预测 ----------------

    def predict_wait_time_minutes(self, count, current_time=None):
        """服务饱和时的平均等待时间（分钟）。

        :param count: 当前排队人数（人）
        :param current_time: 保留参数。高峰效应已体现在 count 本身，无需再乘系数。
        """
        capacity = self.capacity
        if count <= 0 or capacity <= 0:
            return 0.0
        return round(count / capacity, 1)

    def predict_wait_time_mmc(self, arrival_rate):
        """M/M/c 平均停留时间（排队 + 服务，分钟）。

        :param arrival_rate: 到达率 λ（人/分钟）
        :return: 分钟数；ρ ≥ 1 时返回 None（过载，无法给出有限等待）
        """
        if arrival_rate <= 0:
            return 0.0

        c = self.open_windows
        mu = self.mu
        a = arrival_rate / mu
        rho = a / c

        if rho >= 1.0:
            return None

        sum_terms = sum(a ** n / math.factorial(n) for n in range(c))
        tail = (a ** c) / (math.factorial(c) * (1.0 - rho))
        p0 = 1.0 / (sum_terms + tail)

        lq = (a ** c) * rho * p0 / (math.factorial(c) * (1.0 - rho) ** 2)
        wq = lq / arrival_rate
        return round(wq + 1.0 / mu, 2)

    # ---------------- 展示层 ----------------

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

    # ---------------- 历史与事件 ----------------

    def update_history(self, count):
        self.history.append(count)
        if len(self.history) > 60:
            self.history.pop(0)

    def get_smoothed_count(self):
        if len(self.history) < 3:
            return self.history[-1] if self.history else 0
        return int(round(sum(self.history[-5:]) / 5))

    def add_event_adjustment(self, window_id, adjustment):
        """adjustment 为容量相对变化，如 -0.2 表示容量下降 20%。"""
        self.event_adjustments[window_id] = adjustment

    def clear_event_adjustments(self):
        self.event_adjustments.clear()
