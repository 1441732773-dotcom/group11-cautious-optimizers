# Mini-ImageNet 上的 C-LaProp 消融实验

**研究问题**　相对于普通 LaProp，屏蔽冲突方向和动态放大步长分别有什么作用？同时启用两项规则时表现如何？

四组共用[训练脚本](../../train_mini_imagenet.py)。对每个参数张量，计算动量和当前梯度同号的分量比例 r。放大倍数为 `1 / max(r, 0.001)`。下表以 10 个分量中有 5 个同号为例，展示[两种消融](../mask_only.py)分别改变了什么。

| 方法 | 屏蔽冲突方向 | 动态放大 | 例子中的动量更新 |
|---|---|---|---|
| 普通 LaProp | 否 | 否 | 10 个分量全部更新，保持原步长 |
| 完整 C-LaProp | 是 | 是 | 只更新同号的 5 个分量，步长乘 2 |
| Mask Only | 是 | 否 | 只更新同号的 5 个分量，保持原步长 |
| Scale Only | 否 | 是 | 10 个分量全部更新，步长都乘 2 |

Scale Only 仍计算同号比例来确定倍数，但不拦截冲突方向。四组都保留完整的动量历史，另行计算权重衰减。训练路径不同，每步的同号比例也可能不同。

## 结果

| 方法 | 第 20 轮验证 Top-1 | 最高验证 Top-1 | 最高所在轮次 | 第 20 轮训练损失 | 训练和验证用时 |
|---|---:|---:|---:|---:|---:|
| [普通 LaProp](results_miniimagenet_laprop_seed42_e20.json) | 35.79% | 35.88% | 17 | 1.1922 | 49.62 分钟 |
| [完整 C-LaProp](results_miniimagenet_claprop_seed42_e20.json) | 35.66% | 35.94% | 15 | 0.8940 | 56.94 分钟 |
| [仅屏蔽冲突方向](results_miniimagenet_maskonly_seed42_e20.json) | 39.54% | 39.54% | 20 | 0.3607 | 51.95 分钟 |
| [仅动态放大](results_miniimagenet_scaleonly_seed42_e20.json) | 33.62% | 34.08% | 17 | 1.5765 | 53.75 分钟 |

以第 20 轮验证准确率为主要指标，**仅屏蔽冲突方向表现最好**，比普通 LaProp 多答对 375 张。仅动态放大则少答对 217 张。完整 C-LaProp 比普通版少答对 13 张，但最高验证准确率高 0.06 个百分点，两者表现接近。

| 只改变一项规则 | 其余条件 | 第 20 轮验证准确率变化 |
|---|---|---:|
| 加入方向屏蔽 | 不放大 | +3.75 个百分点 |
| 加入方向屏蔽 | 动态放大 | +2.04 个百分点 |
| 加入动态放大 | 不屏蔽 | −2.17 个百分点 |
| 加入动态放大 | 屏蔽冲突方向 | −3.88 个百分点 |

本次实验只使用种子 42 和一套学习率设置。放大会改变实际步长，因此不能据此断定调低学习率或更换随机种子后仍会得到相同结果。

![四组逐轮验证准确率和训练损失](comparison.png)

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
foreach ($opt in 'laprop','claprop','maskonly','scaleonly') {
    python train_mini_imagenet.py --parquet-dir $shards --optimizer $opt --epochs 20 --num-workers 4 --seed 42 --batch-size 64 --lr 0.0005 --weight-decay 0.05 --output-dir tyq/mini_imagenet
    if ($LASTEXITCODE -ne 0) { throw "Training failed for $opt" }
}
python tyq/mini_imagenet/compare.py
```

重新训练会覆盖同名 JSON。仅查看已有结果时，可直接运行最后一条命令核对配置、逐轮学习率和指标，并重新绘图。
