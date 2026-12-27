import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HOME", str(Path("data/hf").resolve()) if os.name == "nt" else "/root/gpubfree-data/hf")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import timm
import timm.optim
import torch
from datasets import load_dataset
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="vit_small_patch16_224")
    p.add_argument("--optimizer", choices=["adamw", "cadamw", "laprop", "claprop", "maskonly", "scaleonly"], default="adamw")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--parquet-dir", help="Local timm/mini-imagenet train and validation shards")
    p.add_argument("--output-dir", default=".")
    return p.parse_args()


class HFImageDataset(torch.utils.data.Dataset):
    def __init__(self, hf_split, transform):
        self.ds = hf_split
        self.transform = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        sample = self.ds[idx]
        image = sample["image"].convert("RGB")
        label = int(sample["label"])
        return self.transform(image), label


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True

    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    if args.parquet_dir:
        folder = Path(args.parquet_dir)
        files = {split: sorted(str(p) for p in folder.glob(f"{split}-*.parquet"))
                 for split in ("train", "validation")}
        data = load_dataset("parquet", data_files=files, cache_dir=str(folder / "cache"))
        train_hf, val_hf = data["train"], data["validation"]
        if (len(train_hf), len(val_hf)) != (50000, 10000):
            raise ValueError("Incomplete Mini-ImageNet splits")
    else:
        train_hf = load_dataset("timm/mini-imagenet", split="train")
        val_hf = load_dataset("timm/mini-imagenet", split="validation")

    train_ds = HFImageDataset(train_hf, train_tf)
    val_ds = HFImageDataset(val_hf, test_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    print(f"train samples: {len(train_ds)}, validation samples: {len(val_ds)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(args.model, pretrained=False, num_classes=100).to(device)
    base_opt = "claprop" if args.optimizer in ("maskonly", "scaleonly") else args.optimizer
    optimizer = timm.optim.create_optimizer_v2(
        model, opt=base_opt, lr=args.lr, weight_decay=args.weight_decay
    )
    if args.optimizer in ("maskonly", "scaleonly"):
        from tyq.mask_only import MaskOnlyLaProp, ScaleOnlyLaProp
        variant = MaskOnlyLaProp if args.optimizer == "maskonly" else ScaleOnlyLaProp
        optimizer = variant(optimizer.param_groups, **optimizer.defaults)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda")

    torch.cuda.reset_peak_memory_stats()
    best_acc = 0.0
    val_acc = 0.0
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / f"results_miniimagenet_{args.optimizer}_seed{args.seed}_e{args.epochs}.json"
    history = []
    print(args, torch.cuda.get_device_name(), flush=True)
    start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        epoch_lr = optimizer.param_groups[0]["lr"]
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

        scheduler.step()

        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with torch.amp.autocast("cuda"):
                    logits = model(images)
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_total += labels.size(0)

        val_acc = val_correct / val_total
        best_acc = max(best_acc, val_acc)
        history.append(dict(epoch=epoch, lr=epoch_lr, train_loss=running_loss / total,
                            train_acc=correct / total, val_top1=val_acc,
                            seconds=time.perf_counter() - epoch_start))
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={running_loss / total:.4f} | "
            f"train_acc={correct / total:.4f} | "
            f"val_top1={val_acc:.4f} | "
            f"lr={epoch_lr:.6g} | seconds={history[-1]['seconds']:.1f}",
            flush=True,
        )

        result = dict(vars(args), dataset="timm/mini-imagenet", eval_split="validation",
                      train_samples=len(train_ds), val_samples=len(val_ds),
                      gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
                      timm_version=timm.__version__, history=history,
                      elapsed_seconds=time.perf_counter() - start,
                      peak_gpu_memory_gb=torch.cuda.max_memory_allocated() / 1e9)
        if epoch == args.epochs:
            result.update(final_val_top1=val_acc, best_val_top1=best_acc)
        temporary = out.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
        temporary.replace(out)
    print("Saved", out)


if __name__ == "__main__":
    main()
