# 20 轮图像分类实验汇总

数据来源为刘翔提供的组内汇总表和图表。AdamW 系列对应仓库根目录的 20 轮结果。Mini-ImageNet 上的 LaProp 数据来自 [summary.csv](summary.csv)，目前只有汇总指标。文中数值均为 Top-1 准确率。

## 1. 数据与实验设置

- **主实验数据**：`timm/mini-imagenet`（100 类，训练集 50,000 张，验证集 10,000 张）
- **替代数据**：CIFAR-100（100 类，训练集 50,000 张，测试集 10,000 张）
- **模型**：`vit_small_patch16_224`，从头训练
- **优化器**：AdamW 与 C-AdamW
- **训练参数**：epochs=20，batch_size=64，lr=5e-4，weight_decay=0.05
- **随机种子**：42、43
- **指标**：验证/测试集 Top-1 准确率

## 2. 结果汇总

### 每个 seed 的结果

| 数据集 | seed | AdamW 最终 | AdamW 最佳 | C-AdamW 最终 | C-AdamW 最佳 |
|---|---:|---:|---:|---:|---:|
| CIFAR-100 | 42 | 40.86% | 40.86% | 41.02% | 41.02% |
| CIFAR-100 | 43 | 39.66% | 39.91% | 40.43% | 40.43% |
| Mini-ImageNet | 42 | 34.87% | 35.01% | 37.42% | 38.17% |
| Mini-ImageNet | 43 | 35.23% | 35.23% | 35.14% | 35.42% |

### 两个 seed 的平均值

| 数据集 | 优化器 | 平均最终 Top-1 | 平均最佳 Top-1 |
|---|---|---:|---:|
| CIFAR-100 | AdamW | 40.26% | 40.38% |
| CIFAR-100 | C-AdamW | 40.73% | 40.73% |
| Mini-ImageNet | AdamW | 35.05% | 35.12% |
| Mini-ImageNet | C-AdamW | 36.28% | 36.80% |

### 提升情况

- CIFAR-100：平均最终 Top-1 提高 **0.47 个百分点**，两个 seed 中 C-AdamW 都更高。
- Mini-ImageNet：平均最终 Top-1 提高 **1.23 个百分点**；但 seed 42 提高 2.55 个百分点，seed 43 的最终 Top-1 下降 0.09 个百分点，随机波动较大。

## 3. 与论文 Table 4 的比较

论文在 Mini-ImageNet + ViT 上报告 AdamW 72.11% → C-AdamW 73.52%，提高约 1.41 个百分点。

本次实验绝对准确率明显更低，可能受到以下因素影响。

1. 模型从零训练，只训练 20 个 epoch；
2. 使用 `timm/mini-imagenet` 的数据划分和预处理，可能与论文原始设置不同；
3. 只使用了两个随机种子，尚未进行更充分的超参数搜索。

因此，本次只能说明 C-AdamW 在替代设置下**平均趋势与论文一致**，不能宣称完全复现了论文数值。

## 4. 第二组优化器扩展实验：LaProp vs C-LaProp

在 Mini-ImageNet + ViT-Small、20 epoch、batch_size=64、lr=5e-4、weight_decay=0.05、seed=42 的相同设置下，补做了论文 Table 4 中的第二组优化器对比：

| 优化器 | seed | 最终 Top-1 | 最佳 Top-1 | 用时（秒） | 峰值显存（GB） |
|---|---:|---:|---:|---:|---:|
| LaProp | 42 | 35.18% | 35.60% | 2908.68 | 2.600 |
| C-LaProp | 42 | 36.96% | 36.96% | 2868.33 | 2.600 |

最终 Top-1 提升 **1.78 个百分点**，与论文 Table 4 的 LaProp 71.73% → C-LaProp 73.92%（+2.19 个百分点）方向一致。该组只使用一个 seed，结果应作为扩展验证，而不是统计显著的结论。两组并行训练，耗时受共享算力影响。

## 5. 绘图

在仓库根目录执行以下命令。默认读取随附的 summary.csv，计算各组均值并生成三张图。指定独立输出目录可保留原图。

~~~bash
python -m pip install -r tyq/reference_20epochs/requirements.txt
python tyq/reference_20epochs/plot_results.py --out-dir runs/summary
~~~

[LaProp 对比图](figures/miniimagenet_laprop_compare.png) · [论文表 4](https://arxiv.org/html/2411.16085#S3.SS3)
