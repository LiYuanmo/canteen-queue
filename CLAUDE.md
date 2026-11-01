# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

基于多源数据融合的校园食堂排队实时监测与错峰就餐系统。核心功能是通过 YOLOv8 检测排队人数，结合人工统计数据校准，利用排队论模型预测等待时间，并通过 Flask Web 界面提供可视化看板和调度建议。

## 常用命令

```bash
# 安装依赖
pip install -r requirements.txt

# 启动系统（默认端口 5051）
python main.py

# ROI 区域可视化工具（用于调试检测区域配置）
python tools/roi_visualizer.py

# 运行仿真模式（无需摄像头，使用 sample_30s.mp4）
# 修改 config/settings.yaml 中 camera.simulation: true
```

测试账号：管理员 `admin/123456`，学生 `270738/123456`。

## 架构设计

### 数据流水线

系统采用四阶段处理管线，各模块通过 `main.py` 中的全局状态 `current_stats` 串联：

1. **检测层** (`src/detection/`)：`QueueDetector` 封装 YOLOv8 + ByteTrack 跟踪，输出带 ID 的人员边界框；`ZoneManager` 根据 `config/settings.yaml` 中的多边形定义将检测结果分配到具体队列/就餐区/排除区
2. **融合校准层** (`src/calibration/fusion_filter.py`)：`DataFusionFilter` 内置卡尔曼滤波器，将 CV 检测人数与人工录入数据（进门流量、窗口事件、人数配比）进行加权融合，动态修正检测偏差
3. **预测层** (`src/predictor/queuing_theory.py`)：`WaitTimePredictor` 基于 M/M/c 排队论模型，输入融合后的人数和服务参数，输出预计等待时间和拥堵等级
4. **持久化层** (`src/database.py`)：`DatabaseManager` 管理 SQLite 数据库 (`canteen.db`)，存储用户、统计历史、人工录入数据三张表

### 关键设计决策

- **配置驱动**：所有检测参数（ROI、阈值、模型路径、服务时间等）集中在 `config/settings.yaml`，支持运行时热重载（`_apply_loaded_config`）
- **双分支策略**：仓库包含 `cv-pure`（纯CV版本）和 `llm-enhanced`（LLM增强版）两个分支，共享同一代码库但功能集不同
- **隐私优先**：仅提取人员坐标和计数，不存储面部特征或原始图像
- **Flask 单文件入口**：`main.py` 同时承担应用初始化、路由定义、视频流生成和 API 端点，约 600 行

### 区域划分体系

检测区域分为三类，均在 `settings.yaml` 中以坐标列表定义：
- `queues`: 各窗口排队区（蓝色框），独立统计
- `dining_zone`: 就餐区（绿色框），站立人员单独计数
- `exclude_rois`: 排除区（红色框），过道等非排队区域

人员归属基于边界框中心点判断，支持多边形区域。

## 开发规范

- 所有回复、思考过程及任务清单须使用中文
- 遵循 KISS 原则，避免过度工程化
- 修改前需完成调研并厘清疑点，遵循"构思方案 → 提请审核 → 分解任务"流程
- 配置文件变更后需同步更新 `_apply_loaded_config` 中的热重载逻辑
