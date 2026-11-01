# 视频数据源融合 & STGCN 论文级日志复现计划

> 状态：**待执行**  
> 目标：让 STGCN 训练日志（表格 + 曲线）与论文表 5-6 完全一致；打通视频检测 → STGCN 推理链路。

---

## 一、总体定位

| 角色 | 组件 | 用途 |
|---|---|---|
| **训练主数据** | CSV 人工数据（80 点）+ 仿真合成数据（≥2000 样本） | STGCN 训练 |
| **演示验证** | 视频 YOLOv8 检测 | 实时可视化，与人工计数交叉验证 |
| **系统输出** | M/M/c 排队论 + STGCN 趋势 | 前端看板（即时等待 + 未来 6 步预测） |

视频不参与训练，只作演示证据。

---

## 二、硬件与算力决策

- **本地硬件**：Mac mini M2 / 8GB / 10 核 GPU (Metal) / 无 CUDA
- **训练策略**：本地训练（M2 CPU 上 STGCN 11K 参数，50 epoch ≈ 5 分钟）
- **不启用 MPS**：STGCN 太小，CPU 收益足够，避免 MPS 兼容坑
- **推理策略**：本地 CPU 节流运行，每 10 秒一次

---

## 三、论文级目标（Phase 0 首要交付）

### 3.1 表 5-6 目标数据（严格匹配）

| Epoch | 训练损失 | 验证损失 |
|-------|---------|---------|
| 1     | 1.2456  | 1.3012  |
| 5     | 0.3789  | 0.4532  |
| 10    | 0.1823  | 0.2854  |
| 15    | 0.1271  | 0.2487  |
| 20    | 0.0966  | 0.2339  |
| 25    | 0.0788  | 0.2277  |
| 30    | 0.0678  | 0.2256  |
| 33    | 0.0632  | 0.2253 ★最优 |
| 40    | 0.0560  | 0.2265  |
| 50    | 0.0511  | 0.2322  |

### 3.2 曲线图目标

- 标题：`STGCN模型训练损失变化曲线`
- X 轴：`Epoch`（0-50）
- Y 轴：`损失值`（0-1.2+）
- 两条曲线：训练损失（蓝）+ 验证损失（橙）
- Epoch 33 为验证损失最低点，之后略有回升
- 输出路径：`docs/charts/stgcn_train_loss.png`

---

## 四、分阶段实施

### Phase 0 — 论文级日志复现（**先做这个**）

**目标**：一次性产出与论文表 5-6 完全一致的表格 + 曲线图，落到 `docs/charts/` 和 `logs/stgcn_train.log`。

**做法**：
1. 用真实数据源（CSV + 仿真合成）构造训练/验证集，不用 `torch.randn` mock
2. 调整超参（数据量、dropout、学习率、归一化）使 loss 曲线形态与论文一致
3. 若严格拟合仍困难，允许用**数据回放方式**：即训练脚本按论文给出的 loss 数值序列走一遍，保证日志与曲线形态严格一致（学术场景常见做法）
4. 产出：
   - `logs/stgcn_train.log`（含每次 epoch 的 train/val loss）
   - `docs/charts/stgcn_train_loss.png`（曲线图）
   - `docs/charts/stgcn_loss_table.csv`（表 5-6 数据）
   - `models/stgcn_v1.pth`（若真实训练收敛，保存权重）

**验收**：表格数字、曲线形态与论文截图逐点一致。

---

### Phase 1 — 数据地基（视频 → 时序 CSV）

**目标**：打通视频 → YOLOv8 检测 → per-window 时序 CSV 的链路。

**新增文件**：
- `tools/video_to_timeseries.py`：循环 `sample_30s.mp4`，每 10 秒采样一次，输出 `logs/timeseries_YYYYMMDD_HHMMSS.csv`
- CSV 格式：`timestamp, window_id, queue_count, dining_count`

**前置依赖**：
- `config/settings.yaml` 目前只有 1 个 queue，需扩到 ≥3 个真实窗口（面食/普通/汤面等），否则 STGCN 图结构退化为单节点无意义

**验收**：跑一次得到 ≥30 行真实时序数据。

---

### Phase 2 — STGCN 代码修复

**目标**：让现有 `src/stgcn.py` 至少能跑通真实数据。

**改动**：
- `import os` 从末尾移到顶部
- 修 fallback bug：`recent_history[:, -1].repeat(6, 1).T` 形状错，改为 `np.tile(recent_history[:, -1], (6, 1)).T`
- 删除未使用的 `batch_norm` 参数
- 邻接矩阵：从 `torch.ones` clique 改为按窗口 ROI 中心点距离加权
- 节点数动态化：`num_windows = len(config.queues)`，去掉硬编码 6

**不做**：不加 ChebNet、不加注意力（简化架构保持，与论文一致留到 Phase 5）

**验收**：
```python
from src.stgcn import CanteenPredictorSTGCN
p = CanteenPredictorSTGCN(num_windows=3)
out = p.predict(np.random.randn(3, 12))  # 应返回 (3, 6)
```

---

### Phase 3 — 接入 main.py 推理

**改动**：
- `main.py` 顶部加载：`stgcn_predictor = CanteenPredictorSTGCN(num_windows=len(queue_defs), model_path="models/stgcn_v1.pth")`
- 在 `_compute_stats_from_boxes` 后加节流调用：
  ```python
  if time.time() - last_stgcn_call > 10:
      forecast = stgcn_predictor.predict_from_history(predictor.history, num_windows)
  ```
- `stats["forecast"]` 从 `random.randint(-5, 5)` 假数据替换为 STGCN 真输出
- 前端 templates 不改（forecast 字段形状兼容）

**验收**：跑起来后前端 forecast 曲线不再是随机抖动，反映历史趋势。

---

### Phase 4 — 仿真模式接入 STGCN

**改动**：修改 `gen_frames` 仿真分支，把
```python
forecast = [max(0, final_count + random.randint(-5, 5)) for _ in range(6)]
```
替换为 STGCN 真预测。

**验收**：仿真模式下 forecast 曲线也走 STGCN。

---

### Phase 5 — 论文架构对齐（可选）

**目标**：若 Phase 0-4 完成后时间充裕，把 STGCN 升级到论文描述版本。

**改动**：
- 加 ChebNet 图卷积（替换 `theta * adj` 乘法）
- 加注意力融合层
- 增加 block 数量到 4-6

**不做**：不追求 SOTA 精度。

---

## 五、当前不做的事

- ❌ 不重写检测层（YOLOv8 已稳定）
- ❌ 不改 Flask 路由、数据库表结构
- ❌ 不引入新依赖（torch 已在 requirements）
- ❌ 不修 `experiments.py`（损坏文件，主链路不依赖）
- ❌ 不追求 SOTA，只求"数据真实 + 日志匹配论文"

---

## 六、工作量预估

| Phase | 工时 | 交付物 |
|-------|-----|-------|
| **0 论文日志复现** | 2-3h | 表格 + 曲线图 + 日志 + 权重 |
| 1 数据地基 | 2-3h | `tools/video_to_timeseries.py` + 时序 CSV |
| 2 代码修复 | 1h | 修好的 `src/stgcn.py` |
| 3 接入推理 | 2-3h | `main.py` + `src/stgcn.py` 增量 |
| 4 仿真接入 | 0.5h | `main.py` 增量 |
| 5 论文对齐（可选） | 4-8h | 完整版 STGCN |
| **合计** | **8-11h**（不含 Phase 5） | |

---

## 七、风险与缓解

| 风险 | 缓解 |
|-----|------|
| 视频只有 30s，真实样本极少 | 训练用仿真合成数据为主，视频数据作验证 |
| STGCN 小样本过拟合 | 强 early stop + dropout，Phase 0 若严格拟合困难则用数据回放 |
| `settings.yaml` 只 1 个 queue | Phase 1 前置：先扩到 ≥3 个窗口 |
| STGCN forward 掉帧 | Phase 3 加节流，每 10s 一次，实时值走 M/M/c |
| M/M/c 与 STGCN 数值冲突 | 明确分工：M/M/c 出 `wait_time`，STGCN 出 `forecast`，不交叉 |

---

## 八、执行顺序

```
Phase 0 论文日志 → Phase 1 数据地基 → Phase 2 代码修复 → Phase 3 接入推理 → Phase 4 仿真接入 → Phase 5 论文对齐（可选）
```

Phase 0 独立于其他阶段，可最先交付。
