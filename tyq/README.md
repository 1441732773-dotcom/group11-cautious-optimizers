# CIFAR-100 上的 LaProp 与 C-LaProp

同一台 RTX 4060 Laptop 上使用 ViT-Small（vit_small_patch16_224）从头训练。CIFAR-100 共 50,000 张训练图、10,000 张测试图。各组均训练 10 轮，随机种子 42，批次 64，初始学习率 0.0005，余弦退火，权重衰减 0.05，CUDA 混合精度。下表取最后一轮测试准确率，用时含评估。

| 方法 | 测试 Top-1 | 训练损失 | 用时 |
|---|---:|---:|---:|
| [LaProp](results_laprop_seed42_e10.json) | 34.36% | 2.2901 | 23.45 分钟 |
| [C-LaProp](results_claprop_seed42_e10.json) | 34.58% | 2.2812 | 25.02 分钟 |

完整谨慎版在第 2 至 7 轮准确率较低，第 8 轮起反超。最终多答对 22 张，提高 0.22 个百分点，耗时增加约 94 秒。单个随机种子的差距仍需重复实验验证。

[组内 20 轮实验汇总](reference_20epochs/README.md) 中，Mini-ImageNet 验证集上 LaProp 从 35.18% 提高到 36.96%，提升 1.78 个百分点。[论文表 4](https://arxiv.org/html/2411.16085#S3.SS3) 对应提升 2.19 个百分点。各实验的训练预算、数据和评估设置有差别，适合比较各自设置内的提升方向。

## 运行方法

在仓库根目录执行，环境为 Windows、Python 3.11.7、PyTorch 2.7.1 + CUDA 12.6、timm 1.0.22。首次训练由 torchvision 下载数据到 data。以下命令使用 runs 保存新结果。每个 JSON 包含训练配置、逐轮指标、耗时和显存。

~~~powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu126 -r tyq/requirements.txt
.venv/Scripts/python.exe train_cifar100.py --optimizer laprop --epochs 10 --num-workers 2 --output-dir runs
.venv/Scripts/python.exe train_cifar100.py --optimizer claprop --epochs 10 --num-workers 2 --output-dir runs
~~~
