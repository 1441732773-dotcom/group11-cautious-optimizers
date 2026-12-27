import argparse
import json
import os
import random
import time

import numpy as np

os.environ.setdefault("HF_HOME", "/root/gpubfree-data/hf")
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
    p.add_argument("--optimizer", choices=["adamw", "cadamw", "laprop", "claprop", "mars", "cmars"], default="adamw")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=4)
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
    optimizer = timm.optim.create_optimizer_v2(
        model, opt=args.optimizer, lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda")

    torch.cuda.reset_peak_memory_stats()
    best_acc = 0.0
    val_acc = 0.0
    start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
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
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={running_loss / total:.4f} | "
            f"train_acc={correct / total:.4f} | "
            f"val_top1={val_acc:.4f} | "
            f"lr={optimizer.param_groups[0]['lr']:.6g}",
            flush=True,
        )

    elapsed = time.perf_counter() - start
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    result = vars(args).copy()
    result.update(
        dataset="timm/mini-imagenet",
        eval_split="validation",
        train_samples=len(train_ds),
        val_samples=len(val_ds),
        final_val_top1=val_acc,
        best_val_top1=best_acc,
        elapsed_seconds=elapsed,
        peak_gpu_memory_gb=peak_gb,
    )
    out = f"results_miniimagenet_{args.optimizer}_seed{args.seed}_e{args.epochs}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("Saved", out)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

