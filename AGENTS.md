# AGENTS.md — 本项目工作规范（强制自审清单）

> 本文件给当前 agent 套硬约束：**声明"完成/done/改好了"之前，必须跑完下方清单并贴出证据**，否则视为未完成。
> 起因：前几轮反复出现"改完没自测就报完成"导致 bug 漏到下一轮（Infinity 透出、λ 量纲、服务时间训练-推理脱节、predicted_queue 与 wait 不一致）。

## 一、收尾强制清单（每次说"完成"前必跑，逐条贴证据）

### 1. 语法
```bash
python3 -c "import ast;[ast.parse(open(f).read()) for f in <改动的所有 .py>];print('语法 OK')"
```
不通过 = 不许报完成。

### 2. 本次要修的 bug——用 grep/读文件确认源头已改
- 列出本轮要修的具体问题（如"inf 透出 JSON"）
- grep 证据：旧模式已消失、新模式已出现
- 不能只说"应该改了"，必须贴 grep 输出

### 3. 无回归——别把已修的旧 bug 又带回来
检查清单（按项目历史踩过的坑）：
- `grep -rn "similarity_score\|paper_target\|0.2253\|0.2322" cloud/run.py cloud/src/` → 必须空（作弊痕迹）
- `grep -rn "avg_service_time_normal=45\|avg_service_time_noodle=60" cloud/run.py` → 必须空（服务时间硬编码）
- `grep -rn "min(rate.*0.95\|cap \* 0.95" cloud/src/fusion.py` → 必须空（λ 天花板）
- `grep -rn "float('inf')" cloud/src/fusion.py` → 只允许 M/M/c 内部返回处，不允许透出到输出 dict

### 4. 产物合法性（若本轮产出 JSON/CSV）
- `python3 -c "import json;json.loads(open('output_fusion/prediction_result.json').read())"` 严格模式必须成功
- `grep -c "Infinity\|NaN" output_fusion/*.json` → 必须为 0
- 若有 float('inf') 路径：确认 `to_serializable` 兜底 + `json.dumps(allow_nan=False)`

### 5. 物理一致性（若本轮改了预测管线）
- wait_time 与 predicted_queue 是否一致？（同组可相同，但不能 q=8 却 wait=inf 这种矛盾）
- 量纲是否统一？（λ 是组级人/分，cap 是组级人/分，不能单窗口 ΔQ + 组容量）
- 训练-推理服务时间是否同源？（都从 stats 取，不能一个 159s 一个 45s）

### 6. 提交前
- `git diff --stat` 贴出来
- commit message 写清改了哪些 P0/P1（按 ISSUES.md 编号）

## 二、不允许的行为

- ❌ "应该改好了""理论上可行"——不算证据，必须跑命令贴输出
- ❌ 改 fusion.py 时只改 predict() 不看 _generate_advice 是否还兼容
- ❌ 报"完成"但 run.py 的 to_serializable / json.dumps 没同步
- ❌ 把临时脚本（_edit_paper.py、_docx_repair/ 等）留在根目录不清理
- ❌ push 前不跑语法 + grep 清单

## 三、工作流（构思 → 审核 → 分解 → 执行 → 自审 → 报完成）

1. 改前先说方案（改哪个文件、改哪几行、为什么）
2. 执行编辑
3. 跑清单第 1-5 条，贴证据
4. 清理临时文件
5. 报完成时附"已核查"证据块
6. 需要 push 时显式问，得到"push"才推

## 四、当前项目特有约束（来自 CLAUDE.md + 历史教训）

- 所有回复用中文
- KISS，不过度工程化
- cloud/ 是 gitee 独立仓（canteen-gpu）；主分支 src/ 是老批次，非 cloud 算法不动
- output_fusion/ 产物分两源：cloud/output_fusion 是云端 run.py 产出，根 output_fusion 是用户拷给我核对的副本
- 论文 docx 只读，改产物用 python-docx 就地编辑保字体，不从 md 重生成
