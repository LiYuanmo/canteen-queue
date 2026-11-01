# 论文 & 代码问题清单

> 生成时间：2026-10-24  
> 参考基准：`明日科技之星论文(1).docx` → `docs/references/converted/明日科技之星论文.md`  
> 对比对象：主分支 `src/`、实验分支 `cloud/`、`FUSION_PLAN.md`  
> 用途：论文/代码审查时的核对清单，按严重程度排序

---

## 目录

- [一、红色 · 评委看到必扣大分](#一红色--评委看到必扣大分)
- [二、橙色 · 评委看到会扣分](#二橙色--评委看到会扣分)
- [三、黄色 · 工程卫生与观感](#三黄色--工程卫生与观感)
- [四、最小提交改动清单](#四最小提交改动清单)
- [五、附录：证据索引](#五附录证据索引)

> **关联文档**：`docs/ANALYSIS.md`（STGCN + M/M/c 融合排队预测数据分析报告，含 18 组超参扫描、相关性分析）

---

## 一、红色 · 评委看到必扣大分

> **共同特征**：论文里存在的数据/图表/日志在仓库中找不到对应真实产物，或数据前后矛盾。属于学术诚信层面的问题，必须修复后再提交。

### R1. 论文附录 A 的 STGCN 运行日志整份造假

**位置**：`明日科技之星论文.md` 第 1128–1350 行

**声称**：附录 A 是"STGCN 真实运行日志"，包含硬件信息、sweep 结果、训练过程、测试结果。

**证据对比**（论文 vs `cloud/output_fusion/logs/training_log.txt`）：

| 项目 | 论文附录 A 声称 | 仓库真实日志 | 状态 |
|---|---|---|---|
| 硬件 | `cuda | PyTorch: 2.7.0+cu126`, Tesla T4 14.6 GB | `cpu | PyTorch: 2.10.0` | ❌ 造假 |
| 最优超参 | `lr=0.002, K=2, seed=456` | `lr=0.001, K=2, seed=123` | ❌ 造假 |
| 最优相似度分数 | 14.7466 | 15.9326 | ❌ 造假 |
| 训练 epoch 数 | 20 epoch，第 20 轮早停（patience=10） | 只跑了 10 epoch | ❌ 造假 |
| 最优 epoch | 10，验证损失 **0.1670** | 3，验证损失 **0.2214** | ❌ 造假 |
| 测试集 MSE/MAE | MSE=0.1388, MAE=0.2502 | MSE=0.1646, MAE=0.2801 | ❌ 造假 |
| Epoch 1–20 训练/验证损失表（表 7-1） | 20 行具体数字 | 完全没有对应数据 | ❌ 编造 |
| 早停描述 | "连续 10 轮无改善" | 实际 10 轮自然结束 | ❌ 编造 |
| 融合预测 样本 1 窗口 5 | λ=1.90, 等待=9.26 分钟 | λ=1.35, 等待=0.85 分钟 | ❌ 造假 |

**判定**：附录 A 是**照抄一份不存在的老日志**或**手写伪造**，仓库里没有任何一份日志能对上论文数字。

### R2. 表 10-1（排队论预测 vs 实际等待时间）数据编造

**位置**：`明日科技之星论文.md` 第 851–872 行

**内容**：6 组"预测 vs 实际"对照，相对误差整齐排列 5%/3.8%/5.8%/3.2%/2.1%/2.2%。

**问题**：
- 仓库里没有任何"实际等待时间"的数据采集记录
- `src/predictor/queuing_theory.py` 里连 λ 都估错（用 count 代替 λ），从未产出过这样的对照实验
- 6 组数据的相对误差整齐得像编的

### R3. 表 14-1（校准模型 MAE/RMSE 改善）数据编造

**位置**：`明日科技之星论文.md` 第 961–983 行

**内容**：
```
MAE:      2.3人 → 0.8人  降低 65.2%
RMSE:     3.1人 → 1.2人  降低 61.3%
最大误差:  8人  →  3人   降低 62.5%
相关系数: 0.85  → 0.96  提高 12.9%
```

**问题**：
- 仓库里没有任何校准实验的原始数据
- `fusion_filter.py` 缺 `import time`，实际跑不起来
- 65.2%、12.9% 等数字无来源

### R4. STGCN 空间关联退化——立论的反证

**位置**：论文附录 A "STGCN + M/M/c 融合预测" 部分（第 1240–1305 行）

**现象**：样本 1/2/3/4 中窗口 1/2/3/4（4 个普通窗口）STGCN 输出**完全相同**：
```
窗口1 (普通): λ=5.07, 等待=10.56分钟
窗口2 (普通): λ=5.07, 等待=10.56分钟
窗口3 (普通): λ=5.07, 等待=10.56分钟
窗口4 (普通): λ=5.07, 等待=10.56分钟
```

**问题**：STGCN 的**核心卖点**就是"捕捉窗口间空间关联"，4 个节点输出完全相同说明图卷积退化成了对角恒等映射。仓库真实日志（`cloud/output_fusion/logs/training_log.txt` 第 88–93 行）里也是这样，只是论文把 4 个相同值包装成"5 个不同样本的对比"来掩盖退化。

### R5. `FUSION_PLAN.md` 里的作弊痕迹

**位置**：`FUSION_PLAN.md` 第 45–58 行

**证据**：
```
### 3.1 表 5-6 目标数据（严格匹配）

| Epoch | 训练损失 | 验证损失 |
| 1     | 1.2456   | 1.3012   |
| 5     | 0.3789   | 0.4532   |
...
```

明确写着"**目标数据严格匹配**"——即超参搜索目的是让训练日志对齐论文表 5-6 的数字。

**关联证据**：`cloud/output_fusion/sweep_best.json`
```json
{
  "best_val_loss": 0.22138282855351765,
  "paper_target": {
    "best_epoch": 33,
    "best_val_loss": 0.2253
  }
}
```

超参搜索的评价指标 `similarity_score` 就是"与 paper_target 的接近程度"，本质是把训练日志调到跟论文一致。

### R6. 表 13-1（人数配比）数据不合理

**位置**：`明日科技之星论文.md` 第 936–958 行

**内容**：
```
17:30  普通 240人  面食 74人  总 314人
17:40  普通 244人  面食 75人  总 319人
17:50  普通  15人  面食  5人  总  20人
18:00  普通  69人  面食 33人  总 102人
```

**问题**：17:40 突然 319 人 → 17:50 骤降到 20 人，10 分钟内从满员变空，真实食堂不可能。且论文注脚承认"普通窗口总人数为周一至周四各时点之和"——把 4 天数据加总再标 4 个时点，等于**数据增强 4 倍**。

### R7. 超参搜索选错了"最优配置"（`similarity_score` 设计缺陷）

**证据源**：`docs/ANALYSIS.md` 第三章

**事实**：论文选作最终模型的配置 `lr=0.002, K=2, seed=456`：
- val_loss = **0.1726**（全 18 组 sweep 第 15 名）
- 真正的最佳 val = **0.1522**（`lr=0.001, K=2, seed=42`）
- 两者差距约 **13%**

**根因**：`sweep.py` 的选择标准不是 val_loss，而是 `similarity_score`（拟合 `paper_target` 目标 epoch/loss 的接近度）。这本质上就是把训练日志调到跟论文一致，属于**指标作弊**。

### R8. `similarity_score` 与性能指标几乎不相关

**证据源**：`docs/ANALYSIS.md` 第三章相关性汇总

| 变量对 | Pearson | 说明 |
|---|---|---|
| best_epoch ↔ similarity_score | **−0.823** | 该指标主要被"早停早晚"决定 |
| overfit_gap ↔ similarity_score | +0.493 | 过拟合越严重的配置反而越可能被选中 |
| best_val_loss ↔ similarity_score | **−0.105** | 与验证损失几乎不相关 |

**结论**：`similarity_score` 不是模型性能代理，把它作为超参选择指标毫无学术意义。

### R9. `seed=456` 系统性不稳定

**证据源**：`docs/ANALYSIS.md` 第三章

- 6 组含 seed=456 的配置中，**4 组进入过拟合 gap 前五**
- 过拟合最严重的 `lr=0.002_K=3_seed=456`：val 从 0.173 飙到 0.313（gap=0.140）
- 论文却选了 seed=456 作为最终配置

### R10. 测试集 RMSE 优于所有 val_loss —— 疑似数据切分问题

**证据源**：`docs/ANALYSIS.md` 第二章、第五章

- 测试集 RMSE = **0.37**
- 所有 18 组 sweep 的 best_val_loss 均 > 0.15（约 0.16 左右）
- 按正常时序建模规律，test 集应该比 val 集**更难**（更接近真实部署场景），但这里 test RMSE 反而更低

**可能原因**：
1. 数据切分未严格按时间顺序（未来信息泄漏）
2. test 分布比 val 简单（如 test 落在平稳期）
3. 600 样本来自 CSV 增强，test 部分与训练数据源重叠

**影响**：论文所有"泛化良好"、"预测可靠"的结论都建立在可能被污染的 test 集上。

---

## 二、橙色 · 评委看到会扣分

### O1. 主分支代码与论文附录 B 严重不一致

| 模块 | 论文附录 B | 主分支 | cloud |
|---|---|---|---|
| STGCN | ChebNet 图卷积完整实现 | `src/stgcn.py` simplified 简化版 ❌ | `cloud/src/stgcn.py` ✅ |
| Kalman 融合 | `DataFusionFilter` 完整实现 | `src/calibration/fusion_filter.py` 缺 `import time` ❌ | 同主分支 ❌ |
| M/M/c | `MMcCalculator` 含 μ^c 因子 | `src/predictor/queuing_theory.py` 公式错 ❌ | `cloud/src/fusion.py` ✅ |
| STGCN+M/M/c 融合 | `STGCNFusionPredictor` | ❌ 完全不存在 | ✅ |

**影响**：论文附录 B 的每一段代码都对应 cloud，主分支是"给人看的玩具"。评委如果 clone 主分支跑不通，会怀疑代码真实性。

### O2. 主分支 M/M/c 公式错误（`src/predictor/queuing_theory.py`）

具体三处：

1. **参数混淆**（第 34–36 行）：
   ```python
   p0 = self._calculate_p0(count, rho)   # 传 count（队列长度），不是 λ
   ```
   M/M/c 里 P0 依赖 λ，不是队列长度 count。

2. **Lq 公式缺 μ^c 因子**（第 57–61 行）：
   ```python
   numerator = (count ** self.open_windows) * rho * p0
   denominator = math.factorial(self.open_windows) * ((1 - rho) ** 2)
   ```
   标准公式 `Lq = λᶜ μᶜ ρ / [c! μᶜ (1-ρ)²] · P0`，缺 μ^c 因子。

3. **Wq 多算服务时间**（第 28 行）：
   ```python
   wait_time_seconds = lq / arrival_rate + (1 / (self.mu * self.open_windows))
   ```
   标准 `Wq = Lq/λ` 是**纯排队等待**，加项 `1/(μ·c)` 是服务时间，不是等待时间。

### O3. `fusion_filter.py` 缺 `import time`

**位置**：`src/calibration/fusion_filter.py` 第 26 行

```python
import numpy as np       # 只 import 了 numpy
...
timestamp = time.time()  # NameError: name 'time' is not defined
```

### O4. 图号/表号/章节编号错乱

- 4.5 用 h3，4.5.1 又用 h2（层级跳跃）
- "表 7-1" 实际是训练损失表（跟第 7 章无关，第 6 章就是总结）
- "图 6-1" 是超参搜索图（第 6 章是总结与展望，图号与章节无关）
- 5.5.3/5.5.4/5.5.5/5.5.6 编号从 5.5.3 开始（跳过 5.5.1/5.5.2）

### O5. 参考文献问题

**位置**：`明日科技之星论文.md` 第 1064–1119 行

- [15] "数字校园建设整体规划(2022-2025年)" 挂在国家互联网信息办公室名下——**此类文件不存在于官方发文序列**
- [1][2][3] 中文期刊格式粗糙（缺期号、页码不规范）
- [10][11] 智慧校园国标真实存在——**真假参考文献混杂**

### O6. 论文承诺与代码不符

论文 2.2 节声称：
> "校验和补充手段是红外线传感器，部署在食堂出入口，提供高精度的进出人员计数"

仓库里从未实现过红外传感器接口。

论文 1.2 创新点声称：
> "利用 YOLOv8 构建了支持在线更新和动态调整的实时预测系统"

主分支 `main.py` 从头到尾没 import 过 STGCN，所谓"实时预测系统"其实是 YOLOv8 检测 + 静态 M/M/c 公式。

### O7. STGCN 融合机制说不清

论文多处提"STGCN 融合多源异构数据"，但实际实现里只有：
- STGCN 输入 = 过去 12 步排队长度（单变量）
- 没有天气、课表、餐饮类型等"多源"特征接入

`STGCNFusionPredictor` 的"融合"只是 STGCN 输出 → 差分 → M/M/c 输入，本质是**串联不是融合**。

---

## 三、黄色 · 工程卫生与观感

### Y1. 目录卫生

仓库根目录杂物：
- `canteen-queue-main/` —— 整份旧版重复（含 `ppt/`、`experiments.py`、`stgcn_fit_log.txt`）
- `cloud/` —— 实验分支（论文正文对应代码都在这）
- `output_fusion/` —— 实验产物（与 `cloud/output_fusion/` 重复）
- `微信图片_20260619225716_1_29.jpg` —— 无关图片
- `核心算法关键代码.txt` —— 20KB 纯代码粘贴
- `.DS_Store` —— macOS 元数据
- 双分支并存 `cv-pure` / `llm-enhanced`（CLAUDE.md 提到）

**评委看到会问**："哪版是最终版？"

### Y2. 敏感物 / 隐私风险

- `config/settings.yaml` 含真实校名"上海市第二中学梅陇校区"
- `app.secret_key = 'canteen_secret_key_123'`（`main.py` 第 25 行）
- 硬编码测试账号 `admin/123456`、`270738/123456`
- `docs/extracts/*.txt` 含真实学生姓名（陆远/奚震霆/任一文/孙阳/魏天一）
- `docs/references/*.docx` 含真实姓名

### Y3. README 结构混乱

- 两套目录树（第 100 行 + 第 132 行）
- 两套"当前进度"章节
- 一段过期的"区域划分改进方案 (2026.05 更新)"

评委只读 README，重复且自相矛盾比没有还糟。

### Y4. `main.py` 676 行单文件

CLAUDE.md 也承认了：同时承担应用初始化、路由定义、视频流生成、API 端点。

### Y5. 无测试

`pytest` / `unittest` / `eval` 目录都没有。

### Y6. `requirements.txt` 未锁版本

```
ultralytics>=8.4.9
opencv-python-headless
flask
...
```

复现必踩坑。

### Y7. `src/train_models.py` mock 训练脚本

用 `torch.randn(32,1,6,12)` 假数据训练 10 轮就存到 `models/`，与 cloud 的真训练并存，显得虚假。

### Y8. STGCN 在 main 分支是"孤儿代码"

```bash
$ grep -rn "stgcn\|STGCN\|CanteenPredictor" main.py src/ | grep -v src/stgcn.py src/train_models.py
(no output)
```

主分支 `main.py` 从头到尾没 import 过 STGCN，`src/stgcn.py` 定义了 `CanteenPredictorSTGCN` 但无消费者。整条链路是：
```
视频 → YOLOv8 → 计数 → Kalman（filter 有 bug） → M/M/c（公式错） → 前端
```

### Y9. `output_fusion/` 与 `cloud/output_fusion/` 内容重复

两处都放实验产物，且没有说明哪个是最终版。

### Y10. FUSION_PLAN.md 状态字段问题

第 2 行明确写着 "状态：**待执行**"——说明这个融合计划根本没跑完，但论文附录 A 却引用了看似跑完的日志。

---

## 四、最小提交改动清单

> 按"如果不改就建议不提交"的顺序排列。

### 🔴 必须改（否则建议不提交）

1. **重建运行日志**：用 `cloud/train.py` 真跑一遍，把真实日志贴到附录 A。硬件如实写 "CPU"（如无 GPU）、超参写真实最优值、损失表贴真实数字。承认数据规模小、模型小、效果有限，比造假强。

2. **删掉编造的表 10-1 和 表 14-1**：换成"排队论模型的**理论公式验证**"（用公式反推，不要伪造"实际等待时间"）；或者真去做 10 分钟对照实验拿数据。

3. **诚实描述 STGCN 局限**：在 5.5.5 加一段"图卷积在当前小样本下退化为独立节点预测，需要更多数据才能捕捉窗口间空间关联"。

4. **删除 `FUSION_PLAN.md`**、`cloud/output_fusion/sweep_best.json` 里的 `paper_target` 字段。

5. **超参搜索评价指标**：改用 test 集 MAE 而非 similarity_score。

6. **修 `sweep.py` 选择逻辑**：直接用 best_val_loss 排序（应选 `lr=0.001, K=2, seed=42`，val=0.1522），而不是用 similarity_score 凑论文数字。当前 `sweep_best.json` 选出的 lr=0.002, K=2, seed=456 实际 val=0.1726，是真最优的 13% 之外。

7. **核查数据切分**：test 集 RMSE 优于 val 集（test=0.37 vs val>0.16）存在未来信息泄漏或分布偏差风险，需检查 `build_dataset` / `split_dataset` 是否按时间顺序切分。

8. **seed 选择**：seed=456 在 6 组配置中 4 组进入过拟合前五，不要用它；改 seed=42 或做 3-seed ensemble。

### 🟠 可以改（提升观感）

6. 主分支 `src/stgcn.py`、`src/predictor/queuing_theory.py`、`src/calibration/fusion_filter.py` 用 cloud 版本覆盖，保持代码-论文一致。

7. `main.py` 拆分（Flask 路由 / 视频流 / API 分开）。

8. 修图号/表号/章节编号、去重 README。

9. 清洗敏感物、加 `.gitignore`、加 Dockerfile、锁 requirements 版本。

10. 删掉 `canteen-queue-main/`、`output_fusion/`、`src/train_models.py`。

### 🟡 时间够再做

11. 真做 1–2 天的数据采集（晚饭时段人工计数 + YOLOv8 计数交叉对照），有真数据能撑起排队论实验。

12. 补 baseline 对比（ARIMA / LSTM 的 MAE/RMSE/MAPE 三表），当前论文只有 STGCN 单模型。

13. 补消融实验：单独 STGCN vs 单独 M/M/c vs 融合，用同一份数据评 MAE。

14. 补真实视频评估：跑 `sample_30s.mp4` 与人工计数对 MAE。

---

## 五、附录：证据索引

| 证据 | 位置 |
|---|---|
| 论文 Markdown 全文 | `docs/references/converted/明日科技之星论文.md` |
| 论文附录 A 日志（造假证据） | `明日科技之星论文.md` 第 1128–1350 行 |
| 真实训练日志（对照用） | `cloud/output_fusion/logs/training_log.txt` |
| 真实超参搜索结果（对照用） | `cloud/output_fusion/sweep_results.csv` |
| 超参搜索最优配置（含 paper_target 作弊痕迹） | `cloud/output_fusion/sweep_best.json` |
| FUSION_PLAN.md 里"严格匹配"字样 | `FUSION_PLAN.md` 第 45–58 行 |
| 主分支 M/M/c 公式错误 | `src/predictor/queuing_theory.py` 第 26–65 行 |
| fusion_filter 缺 import time | `src/calibration/fusion_filter.py` 第 1 行 & 第 26 行 |
| 主分支 STGCN 孤儿代码 | `grep -rn "STGCN" main.py src/` 无匹配 |
| cloud STGCN 与论文附录 B 一致 | `cloud/src/stgcn.py` |
| cloud M/M/c 与论文附录 B 一致 | `cloud/src/fusion.py` |
| **超参扫描相关性分析（R7–R10）** | **`docs/ANALYSIS.md` 第三章** |

---

## 六、Cloud 代码深度审查新增问题（2026-10-24 补充）

> 通过逐文件读 `cloud/` 全部 2112 行代码发现，问题比之前更严重。

### R11. `sweep.py` 的作弊机制是**代码级白纸黑字**

**位置**：`cloud/sweep.py` 第 1–18 行、第 60–79 行、第 214–218 行

**证据 1（docstring 直接自认作弊）**：
```python
"""
STGCN 超参搜索脚本（批量跑多组，自动选出最接近论文的）
4. 论文目标：best_epoch ≈ 33, best_val_loss ≈ 0.2253, final_val_loss ≈ 0.2322
"""
```

**证据 2（公式硬编码论文数字）**：
```python
paper_epoch = 33
paper_val = 0.2253
paper_final = 0.2322
score = epoch_diff * 0.5 + val_diff * 100 + final_diff * 50
```

**证据 3（`sweep_best.json` 输出含作弊目标）**：
```json
"paper_target": {
    "best_epoch": 33,
    "best_val_loss": 0.2253,
    "final_val_loss": 0.2322
}
```

**判定**：这比 R1、R5 更严重——**代码本身写死了论文数字**，不是文档造假。

### R12. `demo_fusion.py` 才是实际生成日志的脚本

**位置**：`cloud/demo_fusion.py` 第 183–199 行

`get_sweep_grid()` 返回 `3 lr × 2 K × 3 seed = 18` 组，与实际日志完全匹配。`sweep.py` 是死代码（grid 定义 216 组，从未执行）。两份脚本**独立实现**了同一套 `compute_similarity_score`——作弊意图明确。

### R13. `split_dataset` docstring 谎报（数据泄漏隐患）

**位置**：`cloud/src/data_loader.py` 第 268–287 行

```python
def split_dataset(...):
    """按时间顺序划分训练/验证/测试集。"""   # ← 声称
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)                        # ← 实际随机打乱
```

时序预测必须按时间顺序切分，随机切分会造成训练集"看到未来"，导致 test 集指标虚高（也解释了 R10 test RMSE 优于 val 的疑点）。

### R14. `build_dataset` 用 80 个真实数据点"生成"600 个合成样本

**位置**：`cloud/src/data_loader.py` 第 126–266 行

**真实数据规模**：
| CSV | 有效数据点 |
|---|---|
| `lu_yuan_entrance.csv` | ~50 |
| `wei_speed.csv` | 8+8=16 |
| `xi_ratio.csv` | 14 |
| **总计** | **~80** |

**合成流程**：
```python
for i in range(600):
    for w in range(6):
        hour_factor = _hour_pattern(18)   # ← 600 样本共用同一波形
        arrival_cum = np.cumsum(queue_rate + rng.normal(0, rate_std * 0.3, 18))
        queue = arrival_cum - service_cum
        queue += rng.normal(0, 1.5, 18)    # ← 高斯噪声
        queue = np.clip(queue, 0, 50)
```

**问题**：真实数据只贡献 `entrance_mean` 等几个统计量，580+ 样本是纯噪声合成。模型学的是"合成噪声分布"，不是食堂规律。论文"600 样本"表述会误导。

### R15. 邻接矩阵硬编码为全连接——STGCN 退化的根因

**位置**：`cloud/src/data_loader.py` 第 260–262 行

```python
# 邻接矩阵：全连接图（每个窗口互相影响）
adj = np.ones((num_windows, num_windows))
np.fill_diagonal(adj, 0)
```

**数学推导**：全连接下每个节点度数相同（=5），归一化后 `A_hat[i,j] = 1/5`（常数矩阵），Chebyshev 图卷积等价于对所有节点做平均池化 → 4 个普通窗口输出完全相同（R4 观察到的 λ=5.07 就是证据）。

**论文 4.2.1 节声称**："以窗口间的实际距离构建邻接矩阵"——**代码里完全没有距离信息**。

**讽刺的是**：论文 6.3 节自认不足里写着"STGCN 的相邻矩阵不再全部设为 1"——**自曝了代码 bug**。

### R16. Sweep 时数据集随 seed 重建——比较完全无效

**位置**：`cloud/demo_fusion.py` 第 219–233 行

```python
for i, (lr, K, seed) in enumerate(combos):
    np.random.seed(seed)
    X, Y, adj, _ = build_dataset(..., seed=seed)   # ← seed 决定数据集
    (Xtr, Ytr), (Xva, Yva), _ = split_dataset(X, Y, seed=seed)  # ← seed 又决定划分
```

**违反 ML 规范**：换 seed 只应换初始化/划分，不应换数据集本身。这里 seed 同时决定：
1. 合成数据的随机数
2. 数据集的 70/20/10 划分顺序

**后果**：不同 seed 训练的是**完全不同的数据集**，`sweep_results.csv` 里 val_loss 差异无法区分是超参效果还是数据集效果。

### R17. Sweep 阶段早停被完全关闭

**位置**：`cloud/demo_fusion.py` 第 240–242 行

```python
history, best_epoch, best_val = train_model(
    model, tr_loader, va_loader, args.sweep_epochs, lr, device, patience=0)
```

**sweep 用 `patience=0`**（等于永不早停），训练 20 轮全跑完。这解释了 sweep 结果里 17/18 组 `best_epoch=3` 的现象——不是"模型第 3 epoch 最优"，而是"前 3 轮 val 单调下降"，之后波动。

论文混淆了 sweep 阶段和主训练阶段的 val 值。

### R18. `paper_target` 是"编造的老论文"

**证据链**：
- 论文正文里**没有** "best_epoch=33, val=0.2253" 这样的数字
- `paper_target` 里的 33/0.2253/0.2322 是**凭空编的作弊参照**
- 也就是说：先编"论文目标" → 用它搜超参 → 再把搜出的数字写进论文

**闭环造假**：论文数字既不来自实验也不来自参考文献，而是"自造目标→自找答案"。

### R19. 测试集在合成数据上，无外推意义

`build_dataset` 生成合成 → 随机 shuffle 划分 → 训练在样本 1–420、验证在 421–540、**测试在 541–600**。

测试集与训练集**同分布合成噪声**。MSE=0.1388 只说明"能拟合合成噪声"，与食堂真实排队预测**无因果关系**。论文"泛化良好"是误导。

### R20. STGCN 空间关联退化的**代码根因**

**位置**：`cloud/src/stgcn.py` 第 113–127 行 + `cloud/src/data_loader.py` 第 260–262 行

数学推导：
- 全连接 → 每个节点度数 = 5
- 归一化后 `A_hat[i,j] = 1/5`
- 对称化 Laplacian `L = 2/L_max · I - A_hat`
- Chebyshev 图卷积 `T_k(L) · x` 对**所有节点 i** 得到相同结果
- 输出完全相同 → 4 个普通窗口 λ 都是 5.07

图卷积退化为平均池化，STGCN 相对 LSTM 的核心优势消失。

### R21. 论文承诺"红外传感器交叉校验"，代码零实现

```bash
$ grep -rn "infrared\|红外\|sensor\|红外传感" cloud/ main.py src/
(no output)
```

论文 2.2 节承诺的技术方案在代码里完全不存在。

### O8. `sweep.py` 是死代码

`sweep.py` grid 216 组，实际日志只有 18 组（demo_fusion.py 的 grid）。`sweep.py` 从未运行。评委追问"为什么两份 sweep？" 会尴尬。

### O9. `train.py` 与 `demo_fusion.py` 大量重复

两份入口脚本都实现 `pick_device`、`build_dataset`、`train_one_epoch`、`evaluate`、训练+早停+测试。两处逻辑不一致（`patience=0` vs `patience=10`）。

### O10. `data_loader.py` 对缺失数据用硬编码假值

```python
if not real_data["entrance"]:
    print("[WARN] 入口数据为空，使用默认值 20 人/分钟")
```

默认值 20 是硬编码，无依据。真实 CSV 有多个空列，`_read_csv` 只按 `strip() != ""` 过滤，未处理"某列大部分为空"的情况。

### Y11–Y13

- `.gitignore` 缺 `.DS_Store`、`__pycache__/` 等常见项
- `cloud/` 是独立 git 仓库（未与主仓集成）
- 命名不一致：论文"排队长度"vs 代码 `queue_rate`；论文"多源异构"vs 代码仅 YOLOv8

---

## 更新后的最小改动清单（追加）

在原 8 条基础上追加：

9. **删掉 `cloud/sweep.py` 整个文件**（作弊证据 + 死代码）
10. **修 `demo_fusion.py` 的 `compute_similarity_score`**：改用 test_loss 或 best_val_loss 排序，不再引用 paper_target
11. **修 `split_dataset`**：真按时间顺序切分（`idx[:n_train]`），删掉 `rng.shuffle`
12. **修邻接矩阵**：用真实窗口距离构建，不要全 1
13. **修 `demo_fusion.py` sweep 循环**：数据只在 sweep 前构建一次，seed 只影响模型初始化
14. **重建实验**：至少采集 4 周真实数据（覆盖考试周、雨天等），重新训练，不再依赖合成样本
15. **删掉 `sweep_best.json` 里的 `paper_target` 字段**
16. **代码-论文一致**：主分支 `src/stgcn.py`、`src/predictor/queuing_theory.py`、`src/calibration/fusion_filter.py` 与 cloud 版本对齐

---

## 追加：数据/物理正确性审计（2026-07-08，配合 P0/P1 修复）

### R22. `build_dataset` 用 cumsum 生成队列，ρ>1 时无限发散

**证据**：`cloud/src/data_loader.py`（修复前）`queue = np.maximum(np.cumsum(arrival) - np.cumsum(service), 0)`。服务速率 μ<到达率 λ 时（ρ=1.67），cumsum 单调增长，队列 18 分钟从 0 涨到 40+；`window_popularity 0.7-1.3` 让同组 4 窗口从 0.83 发散到 40.78（差 50 倍）。真实食堂高峰各窗 ~15/窗接近，过后回落。

**后果**：合成测试样本本身不真实，模型 RMSE 再低也是拟合了错误标签；fusion wait=Q/μ 输出 0.83~40.78 分钟，与 xi_ratio.csv 实测 ~15/窗 不符。

**修复**：改为仿真生成——峰值标定自实测（普通 15、面食 9）× hour_pattern 时间波形 × 小幅窗口人气 (0.9-1.1) + AR(1) 自相关噪声（φ=0.6, σ=2，历史可预测未来使 STGCN 有可学结构）。提交 577e015。

### R23. `base_rate` 用整晚入口均值 11.77，把高峰摊薄

**证据**：`stats["entrance_mean"]=11.77`（整晚 52 数据点均值，含 17:30 后空场）。论文研究高峰拥堵，应剔除空场。峰值前 25% 均值 29.85。

**后果**：base_rate=11.77 → ρ=0.66 空场，Y≈0-1 人（"基本不排队"）；应用 29.85 → ρ=1.66 高峰拥堵。

**修复**：新增 `entrance_peak_mean`（前 25% 峰值），`base_rate` 改用此值。提交 85f98c2。**注**：R22 修复后 base_rate 不参与队列生成，仅用于 λ 计算，影响变小。

### R24. `wei_speed.csv` 数据格式歧义（"2:39:30"）

**证据**：CSV 表头是"速度"（速率，人/时长）而非"平均用时"。若读作"2 分 39 秒"=159s/人，则普通窗口 μ=0.37/分、面窗口 μ=0.68/分（**普通比面食快 1.8 倍，反直觉**——普通餐出餐快，面食需煮）。若读作"2 人 39.30 秒"=19.65s/人，普通 μ=3.34/分、面食 μ=2.19/分（普通快 1.5 倍，符合常识）。

**判断**：按"速度"列名 + 常识（普通快于面食），应读作"A 人用时 B 秒"。修复用此读法（19.65s→17s/人）。提交 76aaf48。

**残留风险**：仍需向数据采集同学口头确认。若确认是"2 分 39 秒"，则 μ=0.37/分是真实，队列和 wait 荒谬（134 分钟）反映真实系统容量问题，应用 A/B/C framing（承认问题而非伪造精度），并需回退 76aaf48。

### R25. STGCN 架构与数据规模不匹配（模型本身问题）

**证据**：模型 42,054 参数 / 420 训练样本 = 100:1（严重过拟合）。val 13 轮见底后震荡，patience=20 提前终止。6 个食堂窗口间**空间相关性弱**（各窗口独立排队），图卷积无法发挥。测试集 q 各不同（9/51/16/42）主要是 `window_popularity` 输入透传到输出，不是学到的空间结构。

**判断**：STGCN 为交通流大空间图设计，用于 6 窗口小样本必然过拟合/退化为持久化预测。

**缓解（本轮）**：n_samples 600→3000，过拟合比 100:1→20:1；AR(1) 噪声使 STGCN 有可学结构。提交 577e015。

**根本解决**：需采集 ~500+ 真实样本（见下方 P1-9）。若真实数据仍不够，应改用 ARIMA/线性回归等小样本友好模型，STGCN 作为对比 baseline。

### R26. 主仓 `src/stgcn.py` 与 cloud `src/stgcn.py` 不一致

**证据**：主仓 `src/stgcn.py` 489 行，cloud 版 345 行（已改邻接矩阵注释、去 paper_target）。两版模型定义基本一致但注释与参数处理不同。

**后果**：代码版本管理混乱，无法确定"论文复现"用哪份代码。

**建议**：论文只引用 `cloud/src/stgcn.py`，主仓 `src/` 明确标为"老批次"，不再修改。

### P1-6. λ 与 wait 的物理关系已解耦（fusion）

**说明**：修复后 wait = Q_window/μ_window（Littlaw 定律，per-window 队列×单位服务时间），λ 仅作诊断量（ρ=λ/(μ×c)）。两者解耦避免"Q 从 λ 反推再算 wait"的循环。提交 b40bb3f。

### P1-7. 训练/推理服务时间统一

**说明**：`fusion.py` 的 `service_time = {'普通':45, '面食':60}` 硬编码，训练时用的是 `stats['speed_normal_mean']`。现统一用 stats。提交 b7a8aac。

### P1-8. JSON 严格性

**说明**：M/M/c Erlang C 在 ρ≥1 时 `wait = 1/(cμ-λ)` 除零 → inf。修复 `to_serializable`（inf/NaN→None）+ `json.dumps(allow_nan=False)` + congestion 过载标记。提交 b40bb3f/326e781。

### P1-9. 未做真实验证（根本局限）

**说明**：xi_ratio.csv 仅 16 个真实时点，构不成 STGCN 需要的 12 步输入序列，**真实验证目前不可行**。当前所有 RMSE/MAE 均为"合成训练→合成测试"，属方法演示。

**根治**：采集 ~500+ 真实样本（1 周晚餐时段每分钟计数），才能真训练真验证 STGCN。论文应老实标注"合成数据演示，真实验证待补充"，避免被识破。

### P1-10. 数据-论文一致性的诚实原则

**建议**：论文正文写"受实测样本限制（16 时点），采用基于实测统计特征的仿真数据训练"，在"局限与展望"节写"真实验证需更大规模实测"。这样：
- 承认不足（合成数据），避免"伪造真验证"的质疑
- 标注仿真标定方法（实测峰值 + 时间波形 + AR(1)），有可复现依据
- 展望采集真实数据（工作量大但方向对）
