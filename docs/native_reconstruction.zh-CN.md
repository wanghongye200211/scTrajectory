# scTrajectory 通用原生重构方法

这套方法接收固定特征坐标、时间标签和可选数量目标，联合拟合细胞群体的
密度路径、自由质量和动力学场。输入可来自任意数据集；算法不依赖某个 GEO
编号、细胞类型或编码器。完整数学和 API 说明见 [英文方法文档](native_reconstruction.md)。

## 主流程

```text
固定坐标 X + 物理时间 time + 可选 counts
  → 每个时间点内划分训练 / 选模 / 最终评价细胞
  → 联合优化粒子位置、log 质量、势函数、相互作用和局部生长
  → 用直接重构的密度与总质量选择模型
  → 导出逐时间点数量表、分布指标和观测/拟合对照图
```

每个时间点都参与重构。默认细胞划分为80%训练、10%选模、10%最终评价；
也可提供自己的三组行索引。三个集合必须不重叠，并覆盖全部细胞。

## 核心计算

用 K 个带权 Gaussian 核表示群体密度：

\[
\rho_t(x)=\sum_{i=1}^{K}e^{\ell_i(t)}K_h(x-z_i(t)).
\]

- `trajectories`：每个时间节点的粒子中心 z，可训练。
- `log_masses`：每个粒子的 log 质量 ell，可训练。
- `bandwidth`：Gaussian 核宽度，初始化后固定。
- `potential`：时间和位置相关的标量势函数。
- `interaction`：径向、对称的相互作用函数。
- `growth`：时间和位置相关的独立局部生长场。
- `entropy`：通过 softplus 保持为正的熵系数。

每个核的积分为1，因此直接总质量为 `sum(exp(log_masses))`。乘以第一个
时间点的参考数量，即得到直接拟合数量；它与生成了多少个模拟样本无关。

训练同时包含：细胞在归一化 KDE 下的负 log 似然、总质量误差、速度与生长
残差、生长正则，以及支持域和有效样本量的软约束。所有参数共同更新。
逐段 OT 用于初始化路径。可在配置中启用额外的积分质量损失，默认权重为零。

| 配置 | 含义 |
|---|---|
| `rollout_mass_weight_1`、`rollout_mass_weight_3` | 对一段或三段窗口使用平方对数总质量误差 |
| `rollout_mass_every`、`rollout_mass_steps` | 辅助损失的更新间隔和每个观测区间的 Heun 子步数，默认均为 4 |
| `rollout_mass_three_mode` | 默认 `terminal` 只监督末端。`all_endpoints` 连续推进并监督三个端点，`reset_endpoints` 对同一批窗口逐段重置，监督相同端点 |

每个窗口从已拟合位置与质量出发，起点停止梯度。积分对子步内的位置、质量及场保留
梯度。逐端点模式按观测日的窗口覆盖次数倒数加权，使每个观测日获得相同的期望总权重。
`train-native` 和 `all-native` 的 `--start-checkpoint` 可加载同一封存数据的原生模型权重，
并开启新的优化器与学习率调度，用于从同一拟合状态做配对续训。

选模使用直接 KDE 的验证 SWD，加上指定权重的绝对 log 质量误差。
独立积分诊断属于另外的工作流，不决定这个原生重构模型的选择。

## 文件与函数

| 文件 / 函数 | 职责 |
|---|---|
| `native_data.prepare_native` | 检查输入、设定数量目标、转换时间、划分细胞 |
| `native.make_model` | 创建模型并按字段固定初始化随机数 |
| `native.native_validation` | 直接密度和质量的选模指标 |
| `native.fit_native` | 联合训练、日志、选中/末步模型保存 |
| `native_evaluate.evaluate_native` | 在最终保留细胞上计算逐时间点指标 |
| `native_plot.plot_native` | 数量曲线和密度对照图 |
| `physics/model.py` | 标量网络、解析梯度、Gaussian KDE 和诱导场 |
| `physics/experimental.py` | 共享的完整训练目标 |

核心物理模块的计算语法树与原版本相同；版本1.1仅统一格式化其布局。
`SOURCE_MANIFEST.json` 同时记录来源和当前文件哈希。

## 输入和运行

```python
import numpy as np

np.savez_compressed(
    "input.npz",
    X=coordinates,  # [细胞数, 特征数]，例如固定 PCA/AE 坐标
    time=times,     # [细胞数]，原始物理时间
)
```

可选 `count_times[T]` 和 `counts[T]` 为每个时间点提供正数量目标；未提供时
使用划分前的捕获细胞数。可选 `train_rows`、`validation_rows` 和
`evaluation_rows` 保留已有细胞划分，须三者同时提供。

```bash
python -m pip install -e .
sctrajectory prepare-native --input input.npz --output outputs/data/cells
sctrajectory all-native --data outputs/data/cells --output-root outputs \
  --run cells_native --steps 12000 --particles 96 --nodes 33 \
  --seed 20261029 --config configs/native.json --device mps
```

GPU 服务器安装支持 CUDA 的 PyTorch 后，可用 `--device cuda` 训练。CPU 训练使用
`--device cpu`。原生重构评估使用 CPU。输入坐标的缩放由使用者在方法外确定，
本代码不重新训练编码器或改变空间坐标。物理时间默认线性映射到
[0,4]，保留不等时间间隔的相对比例；输出表和图使用原始物理时间。

### 连续生长监督预设

[预设配置](../configs/native_continuous_growth.json)沿用 GSE114412 配对续训验证过的设置。每四个优化步抽取一个连续三段窗口，每段做八个 Heun 子步。窗口内连续推进位置和质量，并在三个观测端点用捕获计数约束积分总量。数据至少需要四个观测时点。

下面的命令从同一数据的基线末步续训。粒子数、节点数与种子应和源检查点匹配。

```bash
sctrajectory train-native --data outputs/data/cells --output-root outputs \
  --run cells_continuous_growth --steps 1200 --particles 96 --nodes 33 \
  --seed 20261029 --start-checkpoint outputs/models/cells_native/final.pt \
  --config configs/native_continuous_growth.json --device cuda
```

### 可选二阶动力学

[二阶预设](../configs/native_second_order.json)设置 `dynamics_order` 为 `2`，
`damping` 和 `acceleration_weight` 均为 `1.0`。原生流程默认使用一阶动力学。
二阶模式在每个时间节点联合拟合位置 \(z_i\)、速度 \(u_i\) 和对数质量 \(\ell_i\)，
将结构化场 \(F_\theta[\rho]\) 解释为单位质量受力。

\[
\dot z_i=u_i,\qquad
\dot u_i=F_\theta[\rho_t](t,z_i)-\gamma u_i,\qquad
\dot\ell_i=g_\psi(t,z_i).
\]

`damping` 为固定的非负阻尼系数 \(\gamma\)，单位为模型时间的倒数。
`acceleration_weight` 为正，控制加速度残差的权重。位置、速度和对数质量按各自
节点区间的长度施加梯形残差约束，数量和归一化分布仍参与训练。质量源沿用粒子局部
速度，因此加速度方程没有额外的反冲项。该模式将
[Wasserstein Residuals](https://arxiv.org/abs/2607.04738) 和
[Double-Stitch](https://arxiv.org/abs/2610.03679) 的残差思路用于非守恒质量模型。

```bash
sctrajectory train-native --data outputs/data/cells --output-root outputs \
  --run cells_second_order --steps 12000 --particles 96 --nodes 33 \
  --seed 20261029 --config configs/native_second_order.json --device cpu
```

使用 `--start-checkpoint` 续训时，源模型和目标模型必须采用同一阶动力学。
`rollout-native` 可对两种动力学的冻结检查点做独立推演，并支持 `cpu`、`mps` 和 `cuda`。

```bash
sctrajectory rollout-native --data outputs/data/cells --output-root outputs \
  --run cells_second_order_rollout \
  --checkpoint outputs/models/cells_second_order/selected.pt \
  --device cpu --dtmax 0.05 --max-cells 256 --seed 20261029
```

独立推演从首个观测时点抽取细胞，以等权重初始化。同一份数据上做配对比较时，
使用相同的 `--seed` 和 `--max-cells`。二阶模式将首个时间节点的已拟合速度按
KDE 权重平均到起始细胞位置。Heun 积分连续推进全程，无重置或投影，并以减半的
最大步长再积分一次以检查数值敏感性。原生选模仍依据直接拟合的密度和数量。

## 输出

- `models/<run>/selected.pt`：按声明指标选中的模型。
- `models/<run>/final.pt`：训练最后一步。
- `results/<run>/native_selected.json/csv/md`：逐时间点直接数量与分布结果。
- `logs/<run>/training.jsonl`：训练目标、梯度和选模指标。
- `figures/_drafts/<run>/`：数量图、分布图的 PNG/PDF/SVG。

分布 W1/W2/SWD 在完整特征空间中计算，模型样本包含实际核宽度；解析 RBF
MMD 直接包含 Gaussian 核方差。二维 PCA 仅用于显示，拟合 PCA 的是训练细胞。
一维输入自动画密度曲线。已有模型可以单独评价末步：

```bash
sctrajectory evaluate-native --data outputs/data/cells --output-root outputs \
  --run cells_native --checkpoint outputs/models/cells_native/final.pt
```

末步报告和图件使用 `native_final` 前缀，不覆盖选中模型的结果。重复实验需
更换 run 名称；输入、源码和模型哈希均会记录。源码库只包含方法、配置、
测试与说明，数据、模型和运行输出由用户在自己的输出目录管理。
