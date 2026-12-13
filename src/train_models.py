"""STGCN + 物理正则训练入口（含消融与 persistence baseline）。

运行：
    python src/train_models.py --epochs 80 --ablation
    python src/train_models.py --csv data/timeseries.csv

数据来源优先级：
    1. --csv 指定的时序 CSV（列：timestamp, window_id, queue_count）
    2. 若不存在，退化为“实测峰值标定的仿真序列”，日志会显式标注 SIMULATED，
       该模式下所有指标只能用于方法联调，不能作为论文结论。

监督设定：
    排队长度 Q 有标签，到达率 λ 无标签，λ 只能通过物理残差被约束——
    这正是 physics-informed 的意义所在。
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.physics import physics_loss
from src.stgcn import STGCN

T_IN = 12
T_OUT = 6
NORMAL_IDS = [0, 1, 2, 3]
NOODLE_IDS = [4, 5]
NORMAL_NOODLE_RATIO = 3.3   # 来自 xi_ratio.csv 平均值


def load_service_times():
    """服务时间必须与推理端同源：统一从 config/settings.yaml 读取。"""
    path = os.path.join(os.path.dirname(__file__), "..", "config", "settings.yaml")
    seconds = 45.0
    try:
        import yaml

        with open(path, "r", encoding="utf-8") as f:
            algo = (yaml.safe_load(f) or {}).get("algorithm", {})
        seconds = float(algo.get("avg_service_time", seconds))
    except (OSError, ValueError):
        pass
    return seconds, seconds


# --------------------------------------------------------------------------
# 数据
# --------------------------------------------------------------------------

def load_timeseries(csv_path=None, num_windows=6):
    """返回 [T, N] 的排队人数序列，以及数据来源标记。"""
    if csv_path and os.path.isfile(csv_path):
        import csv

        rows = {}
        with open(csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows.setdefault(int(row["window_id"]), []).append(float(row["queue_count"]))

        if rows:
            length = min(len(v) for v in rows.values())
            series = np.zeros((length, num_windows), dtype=np.float32)
            for w in range(min(num_windows, len(rows))):
                series[:, w] = rows[w][:length]
            return series, "CSV:" + csv_path

    return simulate_timeseries(num_windows=num_windows), "SIMULATED"


def simulate_timeseries(num_windows=6, minutes=360, seed=42):
    """按实测峰值（普通 15 人/窗、面食 9 人/窗）标定的仿真序列。

    仅用于打通训练链路，不代表真实食堂分布。
    """
    rng = np.random.default_rng(seed)
    t = np.arange(minutes, dtype=np.float32)
    pattern = np.exp(-((t - minutes * 0.45) ** 2) / (2 * (minutes * 0.18) ** 2))

    peak = np.array([15.0] * min(4, num_windows) + [9.0] * max(0, num_windows - 4))[:num_windows]
    popularity = rng.uniform(0.9, 1.1, num_windows)

    noise = np.zeros((num_windows, minutes), dtype=np.float32)
    for i in range(1, minutes):
        noise[:, i] = 0.6 * noise[:, i - 1] + rng.normal(0, 1.2, num_windows)

    series = (peak * popularity)[:, None] * pattern[None, :] + noise
    return np.clip(series, 0, None).T.astype(np.float32)


def build_windows(series, t_in=T_IN, t_out=T_OUT):
    """[T, N] -> X [S, 1, N, T_in], Y [S, N, T_out]"""
    xs, ys = [], []
    for i in range(len(series) - t_in - t_out + 1):
        xs.append(series[i:i + t_in])
        ys.append(series[i + t_in:i + t_in + t_out])
    x = np.asarray(xs, dtype=np.float32).transpose(0, 2, 1)  # [S, N, T_in]
    y = np.asarray(ys, dtype=np.float32).transpose(0, 2, 1)  # [S, N, T_out]
    return x[:, None, :, :], y


def split_dataset(x, y, train_ratio=0.7, val_ratio=0.2):
    """严格按时间顺序切分，禁止 shuffle（避免未来信息泄漏）。"""
    n = len(x)
    i_train = int(n * train_ratio)
    i_val = int(n * (train_ratio + val_ratio))
    return (x[:i_train], y[:i_train]), (x[i_train:i_val], y[i_train:i_val]), (x[i_val:], y[i_val:])


# --------------------------------------------------------------------------
# 训练
# --------------------------------------------------------------------------

def train(config):
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])

    series, source = load_timeseries(config["csv"], config["num_windows"])
    x, y = build_windows(series)

    y_mean = y.mean(axis=(0, 2), keepdims=True)
    y_std = y.std(axis=(0, 2), keepdims=True) + 1e-6
    y_norm = (y - y_mean) / y_std
    # x 为 [S, 1, N, T]，需补一维才能与 [1, N, 1] 逐节点对齐
    x_norm = (x - y_mean[:, None, :, :]) / y_std[:, None, :, :]

    (xtr, ytr), (xva, yva), (xte, yte) = split_dataset(x_norm, y_norm)
    y_mean_t = torch.tensor(y_mean)
    y_std_t = torch.tensor(y_std)

    model = STGCN(config["num_windows"], 1, T_IN, T_OUT)
    adj = model.build_adjacency(config.get("window_positions"))

    service_normal, service_noodle = load_service_times()
    normal_ids = [i for i in NORMAL_IDS if i < config["num_windows"]]
    noodle_ids = [i for i in NOODLE_IDS if i < config["num_windows"]]

    # 逐窗口服务容量（人/分钟/窗），flow 递推是逐节点进行的
    per_node = [60.0 / service_normal] * len(normal_ids) + [60.0 / service_noodle] * len(noodle_ids)
    capacity = torch.tensor(per_node).reshape(-1, 1)

    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    xtr_t, ytr_t = torch.tensor(xtr), torch.tensor(ytr)
    xva_t, yva_t = torch.tensor(xva), torch.tensor(yva)

    best_val, best_state, best_epoch = None, None, 0

    for epoch in range(1, config["epochs"] + 1):
        model.train()
        optimizer.zero_grad()

        q_norm, lam = model(xtr_t, adj)
        data_loss = torch.nn.functional.mse_loss(q_norm, ytr_t)

        # 课程式：前 warmup 轮纯数据损失，之后物理权重线性升到目标值
        progress = max(0.0, (epoch - config["warmup"]) / max(1, config["ramp"]))
        w_phys = min(1.0, progress) * config["w_physics"]

        if w_phys > 0:
            q_real = q_norm * y_std_t + y_mean_t
            phys, _ = physics_loss(
                q_real, lam, normal_ids, noodle_ids, NORMAL_NOODLE_RATIO,
                capacity=capacity, weights=config["term_weights"],
            )
        else:
            phys = torch.zeros(())

        loss = data_loss + w_phys * phys
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            q_val, _ = model(xva_t, adj)
            val_loss = torch.nn.functional.mse_loss(q_val, yva_t).item()

        if best_val is None or val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    metrics = evaluate(model, adj, xte, yte, y_mean_t, y_std_t)
    metrics.update({"source": source, "best_epoch": best_epoch, "best_val": best_val})
    return metrics


@torch.no_grad()
def evaluate(model, adj, x, y, y_mean, y_std):
    """返回原始尺度（人）的 MAE/MSE，并给出 persistence baseline。"""
    model.eval()
    q_norm, _ = model(torch.tensor(x), adj)
    pred = (q_norm * y_std + y_mean).numpy()
    true = y * y_std.numpy() + y_mean.numpy()

    # persistence：未来 = 当前最后一步
    last = x[:, 0, :, -1] * y_std.numpy()[:, :, 0] + y_mean.numpy()[:, :, 0]
    baseline = np.repeat(last[:, :, None], true.shape[2], axis=2)

    def mae(a, b):
        return float(np.mean(np.abs(a - b)))

    def mse(a, b):
        return float(np.mean((a - b) ** 2))

    return {
        "model_mae": mae(pred, true),
        "model_mse": mse(pred, true),
        "baseline_mae": mae(baseline, true),
        "baseline_mse": mse(baseline, true),
    }


# --------------------------------------------------------------------------
# 入口
# --------------------------------------------------------------------------

BASE_CONFIG = {
    "num_windows": 6,
    "epochs": 80,
    "lr": 1e-3,
    "seed": 42,
    "csv": None,
    "warmup": 10,
    "ramp": 20,
    "w_physics": 0.5,
    "term_weights": {"flow": 1.0, "capacity": 1.0, "conserve": 0.0, "ratio": 0.3},
    "window_positions": None,
}

ABLATION = [
    ("data_only", 0.0, {}),
    ("+flow", 0.5, {"flow": 1.0, "capacity": 0.0, "conserve": 0.0, "ratio": 0.0}),
    ("+flow+cap", 0.5, {"flow": 1.0, "capacity": 1.0, "conserve": 0.0, "ratio": 0.0}),
    ("full", 0.5, {"flow": 1.0, "capacity": 1.0, "conserve": 0.0, "ratio": 0.3}),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--csv", default=None)
    parser.add_argument("--ablation", action="store_true")
    args = parser.parse_args()

    runs = ABLATION if args.ablation else [(None, BASE_CONFIG["w_physics"], BASE_CONFIG["term_weights"])]

    print(f"{'配置':<12} {'来源':<14} {'模型MAE':>8} {'基线MAE':>8} {'提升':>8} {'最优轮':>6}")
    print("-" * 62)

    for name, w_phys, terms in runs:
        cfg = dict(BASE_CONFIG)
        cfg.update({"epochs": args.epochs, "csv": args.csv, "w_physics": w_phys, "term_weights": terms})
        m = train(cfg)
        gain = (m["baseline_mae"] - m["model_mae"]) / max(m["baseline_mae"], 1e-6) * 100
        label = name or "physics"
        print(f"{label:<12} {m['source'][:13]:<14} {m['model_mae']:>8.3f} "
              f"{m['baseline_mae']:>8.3f} {gain:>7.1f}% {m['best_epoch']:>6d}")

    if args.ablation:
        print("\n注：conserve 项需要入口流量序列，当前数据源未提供，权重固定为 0。")


if __name__ == "__main__":
    main()
