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
逐段 OT 只初始化路径；这个原生重构流程不使用额外 OT 教师或端点积分损失。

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

没有 Apple MPS 时显式使用 `--device cpu`。输入坐标的缩放由使用者在方法外
确定，本代码不重新训练编码器或改变空间坐标。物理时间默认线性映射到
[0,4]，保留不等时间间隔的相对比例；输出表和图使用原始物理时间。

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
