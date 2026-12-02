# EBE 实验包：Explain Before Execute（SAGAI 2027 短文）

LLM Planner（Qwen3.5-9B，vLLM，RTX 4090）提出自适应方案；独立的 Assurer（只用 CPU，不含 LLM）根据数据训练的需求模型、精确 SHAP 和反事实生成**保障制品**，再决定 ACCEPT / REPAIR / FALLBACK；最后由 XDA-II 的 MDP 仿真器测量实际结果。

Assurer 按框架（Framework.docx）的五步工作，对应代码：

| 步骤 | 做什么 | 代码 |
|---|---|---|
| 1 预测后果 | 当前配置 → 提议配置，各需求的预测满足概率及其变化；效率代理（mission speed、energy use） | `framework.consequences`、`framework.quality_profile` |
| 2 解释 | 每个被改动的参数对每条需求的贡献（以当前配置为基准的精确 Shapley，16 次预测）；不良后果清单；另有对背景样本的全局 SHAP | `explain.baseline_shapley`、`explain.ExactShapley` |
| 3 反事实备选 | 三种规则：toward_safe（沿方案→安全模式的线段找第一个达标点）、nearest（离方案最近的达标点）、efficient（达标点中 QD 最小）；加上安全模式 | `counterfactual.PlanCounterfactual` |
| 4 约束检查 | 对提议方案和每个备选逐条检查：每条 p ≥ τ；可选风险余量 ≥ ρ、运行约束（YAML 配置） | `framework.check_constraints`、`framework.OperationalConstraints` |
| 5 选择 | 通过 → ACCEPT；否则执行主规则的备选（REPAIR），找不到 → 安全模式（FALLBACK） | `artifact.Assurer.assess` |

效率代理：基准没有能耗或任务时间的测量，所以用文档化的代理，与基准理想点 [100,0,0,0] 和 Planner 的说明一致。mission speed = 巡航速度/100（越高越好）；energy use = 分辨率、照度、控制响应度的均值/100（越低越好）。
设计依据是实验方案文档（不在本仓库，只在本地 `2nd_paper/docs/`）。

## 1. 模块与文件

| 模块 | 文件 | 说明 |
|---|---|---|
| M0 | `ebe/config.py`、`configs/*.yaml`、`scripts/`、`envs/` | 常量、实验参数（YAML 覆盖默认值）、环境与启动脚本 |
| M1 | `ebe/data.py` | 数据集、60/40 划分（seed 42，与 XDA/GLASS 相同）、情境抽样、自然语言渲染、质量距离 QD |
| M2a | `ebe/oracle/simulator.py`、`ebe/oracle/mdp_oracle.py` | 仿真器单次运行（修复了全局状态泄漏、命令行参数冲突、随机种子）；多进程批量 + 缓存 + 命令行 |
| M2b | `ebe/oracle/analytic.py` | 精确转移概率（与仿真器使用的概率逐位相同），用于诊断和阈值分析 |
| — | `ebe/oracle/constraints.py`、`ebe/oracle/step0.py` | v1/v2/v3 三组阈值与判定；Step 0 验证 |
| M3 | `ebe/assurer/models.py` | 每条需求一个分类器（GBM/HGB/RF，5 折 CV 的 AUC 选优），报告 AUC/Brier/ECE |
| M4 | `ebe/assurer/explain.py` | 精确的干预式 SHAP（枚举 2⁹ 个联盟，概率空间）；调整的逐参数归因（baseline Shapley） |
| M5 | `ebe/assurer/counterfactual.py` | 方案反事实的三种规则（toward_safe / nearest / efficient，11⁴ 网格）；环境反事实与风险余量 |
| — | `ebe/assurer/framework.py` | 框架第 1、2、4 步：调整后果、质量属性与效率代理、约束检查、运行约束、副作用核对 |
| M6 | `ebe/assurer/artifact.py` | 五步流程、保障制品 JSON + 文字说明 + 决策；离线变体；理由一致性检查 |
| M7 | `ebe/planner/prompts.py`、`ebe/planner/llm_client.py`、`ebe/planner/check.py` | 提示词与 JSON schema；OpenAI 兼容客户端（结构化输出、重试、缓存）；连通性检查；`MockLLM` 用于无 GPU 联调 |
| M8 | `ebe/baselines/selfcheck.py` | 变体 B：同一 LLM 自检，最多修改 2 轮，仍不通过则回退 |
| M9 | `ebe/runner.py` | 分阶段运行器（可断点续跑，每个阶段可单独重跑） |
| M10 | `ebe/analysis/` | 指标、配对检验（McNemar、Wilcoxon、聚类 bootstrap、Â12、Holm）、图；试验判断规则与论文示例挑选；`consequences.py`：用解析 oracle 检验 Assurer 和 LLM 所说的后果方向 |

**独立性（教授意见第 2 点）在代码里的保证**：`Assurer.assess(of, cf_plan, cf_current=...)` 只接收数值，没有任何接收理由或 claims 的参数（单元测试会检查）。LLM 的理由和所说的影响只在决策之后由 `rationale_check` / `side_effect_check` 与模型对照，用于报告。
**措辞（第 1 点）**：制品的文字说明一律是 "expected to … / confidence, not a guarantee"。

## 2. Step 0 结论（2026-11-27，已完成；结果只在本地 `results/step0/`，`results/` 不入库）

- **阈值**：数据集标签对应不带后缀的阈值（v1）加上仿真器的 80% HDI 重叠判据。重新仿真 300 行时，四条需求的准确率为 0.87 / 0.86 / 0.91 / 0.87；v2/v3 几乎从不判为满足。
- **映射**：`req_0..3` = R1（误分类）、R3（接触）、R4（碰撞）、R2（安全距离），即原方案的推测成立。
- **仿真噪声**：同一配置跑两次，结论一致的比例只有 0.85–0.92。所以每个执行配置重复 3 次，SR 取平均。
- **R3（接触）**：按真实转移概率算，任何配置都不满足；它的满足率完全来自 HDI 判据的宽松。所以 ground truth 必须用仿真器，不能用解析值代替。
- **耗时**：单次仿真约 1.8 s，仿真成本很低。
- **可行性**：安全模式 [5,100,100,100] 只在约 30% 的环境里成功率 ≥ 0.5，即"可行"情境约占 30%；成功率 ≥ 0.75 的只有约 10%。
- **基准本身的性质**：按真实转移概率，任何环境里都不存在四条需求全满足的配置。
  - firm obstacle = 0 时 R4 必然超限：碰撞概率 0.12 > 0.10。
  - firm obstacle = 1 时 R3 必然超限：接触概率 0.07 > 0.05。
  - 所有"满足"都来自仿真器 80% HDI 判据的统计宽松，所以仿真结果本质上是概率性的。
  - 这正好支撑"confidence, not guarantee"的论点。

### 本机预试验（mock 方案，真实的 Assurer 和仿真器设置；结果只在本地 `results/prepilot_mock/`）
- 修复结果并不可靠。"离方案最近、且每条 p ≥ τ"的修复点在仿真中只有约 0.29 的成功率。
- 原因是这些修复点集中在 firm obstacle = 1 的情境，并落在训练数据稀疏的角落（速度≈0、照度=100），模型在那里高估了 R3：预测 0.83，实际 0.33。这是反事实在模型多重性下不稳健的典型表现。
- 因此在同一批 LLM 方案上，离线多算两种修复变体，不增加 LLM 成本：
  - **C-RM0.1**：修复目标要求 p ≥ τ + 0.1。
  - **C-ENS**：修复点必须在 GBM、HGB、RF 三个模型下都达标。
- 主 C 用哪一种，由真实 LLM 的试验结果决定。

### 试验（2026-12-01）后的设计调整（2026-12-02）
- 试验中最近点修复（nearest）同样不稳：可行情境修复后 SR 只有 0.38，而安全模式 S 是 0.67。
- 用模拟器重新标注训练数据后，模型校准明显改善（Brier 0.093 → 0.065，原标签把 R3 高估到 0.49，实际 0.34），区分能力小幅提高（AUROC +0.02–0.03）；额外补充安全区附近的样本没有帮助。
- 因此主实验（`configs/main.yaml`）改为：`train_labels: simulator`、`repair_rule: toward_safe`，nearest 和 efficient 作为离线变体 C-NEAR、C-EFF。
- 用新的 Assurer 重新评估试验中的同一批 LLM 方案（不调用 LLM）：`configs/pilot_fw.yaml`，见 3.4。

## 3. 在 4090 服务器上运行（命令行；代码和结果经 GitHub 中转）

### 3.1 获取代码（GitHub 中转；仓库必须是私有的）
本仓库就是实验包本身。它包含：
- 代码、配置、脚本、notebook、测试；
- `data/dataset5000.csv`：RR 数据集，来自 XDA-II / GLASS 复现包，CC-BY-4.0；
- `envs/` 里的仿真器 wheel 和 `ebe/oracle/rr_model/`：同样来自 XDA-II，CC-BY-4.0。

不包含 `results/`、虚拟环境和 `.claude/`。

服务器一次性配置（用 SSH，不用账号密码）：
```bash
git config --global user.name "<名字>"; git config --global user.email "<邮箱>"
command -v ssh-keygen || conda install -y -c conda-forge --override-channels openssh   # 容器里常常没有 ssh
mkdir -p ~/.ssh && chmod 700 ~/.ssh
ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519 -C "4090-server"   # 已有密钥就跳过
cat ~/.ssh/id_ed25519.pub     # 加到 GitHub：仓库 Settings → Deploy keys → Add，勾选 Allow write access
ssh -T git@github.com         # 第一次输入 yes；看到 "successfully authenticated" 即可
git clone git@github.com:<用户名>/<仓库名>.git ~/ebe && cd ~/ebe
# 已经用 HTTPS 克隆过的：git remote set-url origin git@github.com:<用户名>/<仓库名>.git
```
如果 `ssh -T` 超时（22 端口被封），让 SSH 走 443 端口：
```bash
printf 'Host github.com\n  Hostname ssh.github.com\n  Port 443\n  User git\n' >> ~/.ssh/config
```

| 方向 | 发起端 | 接收端 |
|---|---|---|
| 代码：本地 → 服务器 | Mac：`git add -A && git commit -m "..." && git push` | 服务器：`git pull` |
| 结果：服务器 → 本地 | 服务器：`bash scripts/push_results.sh pilot` | Mac：`git pull` |

### 3.2 建环境（一次性；可以重复运行）
```bash
bash scripts/setup_env.sh           # 环境 "ebe"：Python 3.11 + 仿真器 + Assurer + 分析，最后跑单元测试
bash scripts/setup_llm_env.sh       # 环境 "ebe-llm"：vLLM（与 ebe 分开，因为 vLLM 自带 torch/numpy 版本）
```
- 两个脚本会自动选择工具，顺序是 uv → conda → python3.11。uv 装在 `~/.local/bin` 里也能找到。conda 走 conda-forge 频道。
- 已经存在的 conda 环境 `ebe` / `ebe-llm` 会被直接复用，不会重装。
- 无论用哪种工具，最后都统一成 `.venv/bin/python` 和 `.venv-llm/bin/vllm`。
- 日志在 `results/logs/setup_*.log`。最后一行是 `[setup] OK ...` 才算成功。

### 3.3 启动 LLM 服务器（后台运行，断开 SSH 也不会停；不需要 tmux）
```bash
bash scripts/start_llm.sh            # 后台启动 vLLM；第一次会下载约 19 GB 的模型
tail -f results/vllm.log             # 出现 "Application startup complete" 即就绪；Ctrl-c 只是退出查看
bash scripts/llm_status.sh           # 随时查看：进程是否在跑、服务器是否就绪、日志最后几行
.venv/bin/python -m ebe.planner.check --config configs/pilot.yaml --n 2 --show-prompt
bash scripts/stop_llm.sh             # 用完后停止，释放显存
```
- `check` 会打印方案 JSON、耗时和 token 数。如果提示 "reasoning content present"，说明思考模式没关掉。
- 显存不够时：`bash scripts/stop_llm.sh && bash scripts/start_llm.sh --quantization fp8`。
- 如果 vLLM 不认识 `--language-model-only`：`TEXT_ONLY=0 bash scripts/start_llm.sh`。
- 想用 tmux 的话，没有 sudo 也可以装：`conda install -c conda-forge tmux`。

### 3.4 试验（目标：12/3 前完成）
```bash
bash scripts/run_bg.sh configs/pilot.yaml     # 后台运行，约 15–20 分钟；会打印日志文件的确切路径
bash scripts/run_status.sh pilot              # 随时查看：是否还在跑 + 最近的进度
bash scripts/push_results.sh pilot            # 等 run_status 显示 not running 且日志里有 advice 后再推送
```
- **规模**：20 个情境 × k=5，所有变体都跑。
- **输出**：日志在 `results/logs/`，结果在 `results/pilot/`，最后会打印判断规则的结论（`ebe.analysis.pilot`）。
- **在服务器上直接看结果**：`less results/pilot/analysis/summary.md`。
- **中途停止**：`kill -- -$(cat results/pilot.pid)`。重跑时已完成的部分会自动跳过（LLM 调用和仿真都有缓存）。
- **用新的 Assurer 重新评估试验的方案**（不需要 GPU，约 15 分钟，主要是重新标注 5000 行）：
  ```bash
  bash scripts/run_bg.sh configs/pilot_fw.yaml --reuse-from pilot --stages models,assure,decisions,oracle,merge,analyze
  bash scripts/push_results.sh pilot_fw
  ```
- **按方案第 4.3 节调整**：
  - A 在可行情境上成功率 > 85%：把抽样偏向更难的情境。
  - 可行情境太少：增大 `pool_size`。
  - JSON 合法率低：检查 vLLM 版本。

### 3.5 正式实验（12/10–12/13）
```bash
bash scripts/run_bg.sh configs/main.yaml
bash scripts/push_results.sh main
```
`configs/main.yaml` 的规模是 100 个情境 × k=5，可行情境占 70%（按试验结果调整）。

结果（本地 `git pull` 之后）：
- `results/main/analysis/summary.md`：全部表格。
- `analysis/figures/`：校准图、风险余量图、SR–QD 权衡图。
- `analysis/example_cases.json`：Fig. 1 的候选案例。
- `notebooks/04_results.ipynb`：可选，在本地用 Jupyter 或 VS Code 查看。

只重跑某几个阶段（例如改了 τ 以后）：
```bash
bash scripts/run.sh configs/main.yaml --stages assure,decisions,oracle,merge,analyze
```

### 3.6 预计耗时（16 核 + 4090）
| 阶段 | 试验 | 正式 |
|---|---|---|
| 训练数据重新标注（仿真，只做一次，有缓存） | 5000 次，约 7 分钟 | 同左（已缓存则 0） |
| 可行性筛选（仿真） | 200×6 次，约 3 分钟 | 600×6 次，约 8 分钟 |
| Planner + 自检（LLM，并发 16） | 约 100 + 200 次调用，约 5 分钟 | 约 500 + 1000 次调用，约 20–40 分钟 |
| Assurer（CPU，含各离线变体） | 100 个方案，约 2 分钟 | 500 个方案，约 10 分钟 |
| 仿真执行配置（试验 ×3，正式 ×5） | 约 1500 次，约 3 分钟 | 约 10000 次，约 20 分钟 |

## 4. 不用 GPU 的联调（Mac 上）
```bash
.venv/bin/python -m pytest -q tests                              # 19 个单元测试
.venv/bin/python -m ebe.runner --config configs/smoke.yaml       # mock LLM，全流程约 1 分钟，数字无意义
.venv/bin/python -m ebe.runner --config configs/prepilot_mock.yaml   # mock 方案 + 真实设置，约 8 分钟
```

## 5. 输出文件（`results/<run_id>/`）
- `config.yaml`：本次运行的完整配置。
- `models.pkl`、`models_report.json`：Assurer 的需求模型及测试指标。
- `labels_simulator.csv`、`labels_report.json`（`train_labels: simulator` 时）：重新标注的标签，以及与原标签的一致率。
- `situations.jsonl`、`feasibility_pool.jsonl`：情境，以及可行性筛选（安全模式的仿真成功率）。
- `plans.jsonl`、`selfcheck.jsonl`：LLM 方案、变体 B 的自检和修改记录。
- `artifacts.jsonl`：每个方案的保障制品（五步：consequences、attribution、constraints_plan、alternatives、decision/selected），副作用核对，以及各变体的决策。
- `decisions.jsonl`：每个（方案，变体）实际执行的配置。
- `results_long.csv`：每个（方案，变体）的仿真结果（SR、各需求满足率、QD、决策）。
- `plans_wide.csv`：每个方案一行，含 A 的仿真结果、Assurer 预测、风险余量、B/C 决策、副作用计数、各备选是否找到、耗时，用于 RQ2/RQ3。
- `consequences_long.csv`：每个（方案，被改动的参数，需求）一行：Assurer 的贡献、LLM 的说法、解析 oracle 给出的真实贡献。
- `analysis/`：`summary.md`、各表 CSV、`figures/`、`example_cases.json`。

两个缓存在所有运行之间共享：`results/oracle_cache.jsonl`（仿真）和 `results/llm_cache.jsonl`（LLM）。重跑时不会重复付出成本。

`results/` 整个不入库（`.gitignore`）。只有 `scripts/push_results.sh` 会把某次运行的小文件强制提交，模型 `.pkl` 和缓存不提交。

## 6. 变体与指标（简表）
- **变体**：
  - A：LLM-only
  - B：同一 LLM 自检 + 最多 2 轮修改，仍不通过则回退
  - C：LLM + Assurer（τ=0.8；不通过时执行主规则 toward_safe 的备选，找不到则回退）
  - C-NEAR / C-EFF：同样的决策，但备选分别用 nearest / efficient 规则
  - C−CF：去掉修复
  - C-RM0.1：修复目标要求 p ≥ τ + 0.1（主规则）
  - C-ENS：修复点必须在三个模型下都达标（主规则）
  - C+R0.05 / C+R0.1：决策时额外要求风险余量
  - C@τ0.7 / C@τ0.9：τ 敏感性
  - S：总是执行安全模式
  - N：保持当前配置（不适应）
- **分层**：
  - all：全部情境
  - feasible / infeasible：安全模式在 6 次仿真中的成功率是否 ≥ 0.5
  - reliable：安全模式成功率 ≥ 0.75
- **指标**：
  - SR：多次仿真中四条需求全满足的比例（试验 3 次，正式 5 次）；方案"失败"指 SR < 0.5。
  - QD：到理想点 [100,0,0,0] 的归一化距离。
  - 回退率 / 修复率、不安全执行率。
  - 检出率 / 误报率（以 A 方案的仿真失败为正例）。
  - 修复成功率（按规则）、校准（Brier、ECE、可靠性图）、风险余量分档的失败率、理由一致性。
  - 后果的正确性：Assurer 和 LLM 所说的"某参数改动让某需求变好/变差"，与解析 oracle 的真实贡献比较（方向正确率、不良后果的精确率和召回率）；LLM 是否提到了 Assurer 找出的不良后果。
  - 开销：Assurer 各步骤的 ms，LLM 的秒数。

## 7. 注意事项
- 采样参数：T=0.7、top_p=0.8、top_k=20，与模型卡的非思考模式一致。模型卡建议的 presence_penalty=1.5 这里设为 0，因为输出是很短的 schema 约束 JSON，惩罚项会让重复出现的枚举值和数字产生偏差。可以在 YAML 里修改。
- 仿真器的进程池：Linux 上用 fork，macOS 上用 spawn。如果沙盒禁止信号量，会自动退回到单进程。
- 如果要在 rosa 集群上跑仿真，必须提交作业，不能在 login 节点上跑。
- 来源：`ebe/oracle/rr_model/` 原样取自 XDA-II 复现包（CC-BY-4.0）；`envs/mdp_simulator-0.1.12-*.whl` 来自同一个包。
