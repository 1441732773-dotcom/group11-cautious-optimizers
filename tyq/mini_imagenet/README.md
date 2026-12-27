# Mini-ImageNet 上的 C-LaProp 消融实验

**研究问题**　屏蔽与当前梯度冲突的更新后，再放大剩下的更新，能否提高验证准确率？

两组共用[训练脚本](../../train_mini_imagenet.py)。对每个参数张量，先保留动量和当前梯度同号的分量，记保留比例为 r。完整版将保留的更新乘以 `1 / max(r, 0.001)`，[消融版](../mask_only.py)直接应用保留的更新。两组都保留完整的动量历史。例如 10 个分量中有 5 个通过判断，两组都只更新这 5 个分量，完整版把它们的步长放大为原来的 2 倍。这里的步长仅指动量更新，权重衰减在两组中另行计算。

## 结果

| 方法 | 第 20 轮验证 Top-1 | 最高验证 Top-1 | 最高所在轮次 | 第 20 轮训练损失 | 训练和验证用时 |
|---|---:|---:|---:|---:|---:|
| [完整 C-LaProp](results_miniimagenet_claprop_seed42_e20.json) | 35.66% | 35.94% | 15 | 0.8940 | 56.94 分钟 |
| [仅屏蔽冲突方向](results_miniimagenet_maskonly_seed42_e20.json) | 39.54% | 39.54% | 20 | 0.3607 | 51.95 分钟 |

去掉放大后，第 20 轮验证准确率提高 **3.88 个百分点**，在同一万张验证图中多答对 388 张。消融版在全部 20 轮的验证准确率均高于完整版，第 10 轮已达到 36.87%，超过完整版的最高值。 只测试了一个随机种子和一套学习率设置。两组都会屏蔽冲突方向，因此这次实验无法单独判断屏蔽本身的作用。

![两组逐轮验证准确率和训练损失](comparison.png)

## 实验设置

- [timm/mini-imagenet](https://huggingface.co/datasets/timm/mini-imagenet/tree/bd8779f9d33c061ea6e75fdd3bce4e43dd679060/data) 共 100 类，每类训练 500 张、验证 100 张。使用全部 50,000 张训练图和 10,000 张验证图。Top-1 表示模型首选类别正确的图片占比。
- ViT-Small（`vit_small_patch16_224`）从头训练。训练时随机裁剪到 224×224 并随机水平翻转，验证时缩放短边到 256 后中心裁剪到 224×224。
- 各 20 轮，种子 42，批次 64，初始学习率 0.0005，余弦退火，权重衰减 0.05，交叉熵损失。Windows、Python 3.11.7、RTX 4060 Laptop GPU、CUDA 混合精度。固定种子仍可能出现 GPU 数值差异。

## 复现

在仓库根目录的独立 Python 环境中运行以下 PowerShell 命令。已具备训练环境和本地 Parquet 文件时可跳过安装和下载。下载目录示例保留 Hugging Face 的 data 子目录，本次本地运行用的路径为 `data/mini-imagenet`。

```powershell
python -m pip install -r tyq/mini_imagenet/requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('timm/mini-imagenet', repo_type='dataset', revision='bd8779f9d33c061ea6e75fdd3bce4e43dd679060', allow_patterns=['data/train-*.parquet','data/validation-*.parquet'], local_dir='data/mini-snapshot')"
$shards = 'data/mini-snapshot/data'
python tyq/mask_only.py
foreach ($opt in 'claprop','maskonly') {
    python train_mini_imagenet.py --parquet-dir $shards --optimizer $opt --epochs 20 --num-workers 4 --seed 42 --batch-size 64 --lr 0.0005 --weight-decay 0.05 --output-dir tyq/mini_imagenet
    if ($LASTEXITCODE -ne 0) { throw "Training failed for $opt" }
}
python tyq/mini_imagenet/compare.py
```

重新训练会覆盖同名 JSON。仅查看已有结果时，可直接运行最后一条命令核对配置、逐轮学习率和指标，并重新绘图。
