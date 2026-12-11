# 竞争风险生存训练台 · adc-020
Python 3.9+，仅标准库，CPU本机及真实多进程训练。

```sh
make check
make demo
make bench
```

记录为 UTF-8 NDJSON，每行一名观察对象：id、entry、exit、cause（0为右删失，1..K为互斥原因）、weight（默认1）、revision（默认0）。每条记录以换行结束。完整记录才发布；同身份更高修订替换旧观察；冲突拒收。
时间段是 (前端点,后端点]；恰落分界的事件属于左段。入组以前不计暴露，观察到退出时终止。模型参数是每段每原因的对数发生强度。似然以无事件生存到退出、并在已知事件退出时发生该原因解释观察；训练按观察权重平均。预测条件为起始时刻仍无事件；各原因共享生存量，生存加全部累计发生概率为1。

职责与所有权：observations 的不可变观察及 Cohort 发布版本；stream 持有尚未完成记录；timeline 负责时间域及暴露编译；objective 产生不可变似然贡献；training 持有不可变模型/动量与步号并由父进程完成一次更新；prediction 计算联合概率；diagnostics 负责风险暴露/事件量及MLE；checkpoint 负责完整训练状态和时间口径的校验恢复。CLI把这些能力连成同一链路。各模块只通过返回值/公开方法交接，无共享可变模型。

当前支持精确事件、右删失、延迟入组、固定段强度及已知事件原因。不会把检查区间、重复发作、多状态转移或随访选择机制当作精确事件。研究扩展应保持既有契约兼容。
输入数据为本项目合成观察，无现实个体数据。项目源码为本次原创，采用 MIT 许可。模型背景参见 lifelines 的 PiecewiseExponentialFitter / AalenJohansenFitter 文档；未复制其代码。

多进程浮点汇合允许末位舍入差异；固定负载测试以绝对误差 1e-13 对照集中训练，不承诺跨分片逐位相同。

## 特征依赖的易感混合人群（feature iteration 3）

在原“所有人共用同一多原因过程”的契约之上，新增允许业务上存在的**不易感（治愈）人群**，且易感资格由 8 个固定入组特征的完整模型决定：

- 易感指示 `Z∈{0,1}`：`P(Z=1|x)=σ(a+β·x)`，`x` 为 8 个入组特征（`survival/mixture.py::MixtureVersion`，参数为 `intercept + slopes(8) + log_rates(16×K)` 的**同一个不可变版本**，带 sha256 指纹）。
- 易感者沿用既有分段指数多原因过程：段 `b`、原因 `c` 的对数强度 `θ_bc=log λ_bc`，16 个时间段；不易感者任何目标事件强度恒为 0。
- **入组前无事件是左截断条件**：训练似然以“入组时刻 `e_i` 仍无事件”为条件，分母为人群在 `e_i` 的无事件概率 `D_i=(1-π_i)+π_i exp(-H(e_i))`。因此入组选择本身会改变两类人组成，而不是把入组前时间忽略。
- 每人的易感后验：入组后验 `qE_i=σ(η_i-H(e_i))`；完整观察后验 `q_i`——确定事件者恒为 `1`（不易感质量严格为 0），右删失者 `q_i=σ(η_i-H(t_i))` 为软值。随访截止永远不是“不易感”的硬标签。
- 任意未来窗口 `[start,stop]` 的联合概率（无事件生存 + 各原因累计发生）在窗口起点的无事件条件下给出，并携带该人的易感质量门控；质量恒满足 `survival + Σ incidence = 1`。

解析得分（加权平均负对数似然）为 `∂nll_i/∂η_i = qE_i - q_i` 与
`∂nll_i/∂θ_bc = λ_bc(q_i L_b(t_i) - qE_i L_b(e_i)) - 1[事件=(b,c)]`；
当 `π≡1` 时全部公式逐字退化为旧 `objective.py` 的全易感似然（有测试对照）。
梯度与稠密 Hessian 均经有限差分校验（`tests/test_mixture.py`）。

### 模块与入口

- `survival/optim.py`：仅标准库的 BFGS（Armijo 回退、正定性保护）与自适应 Cholesky 阻尼 Newton；不收敛不返回版本。
- `survival/mixture.py`：模型版本、似然/梯度/Hessian、集中拟合 `fit_mixture`（BFGS + 精确 Hessian Newton 抛光，梯度可达 1e-13 量级）、`posteriors`、`allocation_diagnostics`（软分配诊断：平均特征易感率、入组后组成、软期望质量、0.5 诊断直方图、硬计数仅作诊断）、`predict_window`/`cohort_window`/`window_battery`/`probability_vector`、带哈希的 `save_mixture/load_mixture`。
- `survival/features.py`：按列的 `FeatureColumns`、确定性连续分区 `partition(k)`、列组 `ColumnGroup` 与本地中间量（部分线性预测 `X_o β_o`、本地梯度 `X_oᵀ wh`）。
- `survival/distributed.py`：`DistributedMixtureTrainer`——**多个真实 OS 进程**（默认 fork，可选 spawn）各自持有一个列组；协调者只交换训练中间量（部分线性预测、每主体加权得分、本地斜率梯度、版本提交 ACK），**原始特征列不跨进程集中**，协议消息种类受 `ALLOWED_KINDS` 约束并可审计。
- `survival/scenario.py`：种子 22 / 800 人 / 8 特征 / 16 段的合成生成器（完整过程仿真 + 入组选择 + 行政删失），以及同风险过程、不同易感比例的高/低两群与五轮验收编排。
- `benchmarks/mixture_scenario.py` 与 `make bench-mixture`：运行验收并输出 JSON；`python -m survival.mixture` 是同一编排的 CLI。

### 分布式一致性与原子发布

- 易感概率与原因风险使用**同一个 `MixtureVersion`**；每次求解从同一规范初值确定性开始，收敛后才进入提交。
- 提交为全所有者 ACK 协议：协调者向每个所有者发送同一指纹与各自 β 切片；**全部 ACK 后**协调者才把该版本置为 `published`；任一所有者出错/崩溃/超时，本轮立即中止并回滚尝试，`published` 仍指向上一完整版本，不会发布半次更新（`tests/test_distributed_mixture.py` 含提交失败、中途失败、外部 kill 三类注入）。
- 分布式梯度与集中梯度在同一参数点误差 `<1e-10`；种子 22/800 的全部 20000 个后验+窗口概率与高精度集中参照的最大误差约 `1.3e-9 ≤ 1e-8`。
- 五轮同负载（同一求解 + 全部后验/诊断/窗口预测）中位耗时与父进程 Python 分配峰值对照同语义高精度参照输出；计时不带 tracemalloc，峰值在单独一轮仪器测量（与 `benchmarks/baseline.py` 方法一致），另报 `/proc` RSS 工作集。

### 两群检查（不可互相替代）

高易感群（种子 22，截距 0.9，实测平均易感资格约 0.674，388 事件）与低易感群（同种子同特征列、同原因风险过程、截距 -1.1，实测约 0.333，209 事件）分别检查：每人易感后验归属（高群平均后验显著更高、事件者 q=1、删失者软）与同一未来窗口的各原因事件量（高群窗口累计事件概率/期望计数显著更高）；后验产物与窗口联合概率是两份独立输出，测试断言二者不可互换。

### 验证

```sh
make check            # 35 个测试：旧 13 个契约 + 新 22 个混合/分布式测试
make bench-mixture    # 种子22 五轮验收（JSON，数值门 1e-8、收敛门、两群门）
python3 -m survival.mixture --rounds 5 --owners 2
```

`benchmarks/baseline.py`（旧 seed17/2000/32 段基线）与既有 CLI、checkpoint 契约保持不变。所有输入数据为本项目合成数据，无现实个体信息。
