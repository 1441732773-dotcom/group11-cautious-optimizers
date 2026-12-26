import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import timm
import timm.optim
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--model", default="vit_small_patch16_224")
    p.add_argument("--optimizer", choices=["adamw", "cadamw", "laprop", "claprop", "maskonly"], default="adamw")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--output-dir", default=".")
    p.add_argument("--pilot-batches", type=int, default=0, help="Time N training batches and exit")
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    mean = (0.5071, 0.4867, 0.4408)
    std = (0.2675, 0.2565, 0.2761)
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

    train_ds = datasets.CIFAR100(args.data_dir, train=True, download=True, transform=train_tf)
    test_ds = datasets.CIFAR100(args.data_dir, train=False, download=True, transform=test_tf)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=args.num_workers > 0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers, pin_memory=True,
                             persistent_workers=args.num_workers > 0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(args.model, pretrained=False, num_classes=100).to(device)
    base_opt = "claprop" if args.optimizer == "maskonly" else args.optimizer
    optimizer = timm.optim.create_optimizer_v2(
        model, opt=base_opt, lr=args.lr, weight_decay=args.weight_decay
    )
    if args.optimizer == "maskonly":
        from tyq.mask_only import MaskOnlyLaProp
        # Reuse the same timm parameter groups and hyperparameters as C-LaProp.
        optimizer = MaskOnlyLaProp(optimizer.param_groups, **optimizer.defaults)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda")

    torch.cuda.reset_peak_memory_stats()
    if args.optimizer in ("laprop", "claprop"):
        assert all(group["caution"] == (args.optimizer == "claprop")
                   for group in optimizer.param_groups)
    print(args, torch.cuda.get_device_name(), flush=True)
    history = []
    best_acc = 0.0
    test_acc = 0.0
    start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.perf_counter()
        epoch_lr = optimizer.param_groups[0]["lr"]
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for step, (images, labels) in enumerate(train_loader, 1):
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
            if args.pilot_batches:
                if step == 5:
                    warmup_end = time.perf_counter()
                if step == args.pilot_batches:
                    if step > 5:
                        seconds = (time.perf_counter() - warmup_end) / (step - 5)
                        print(f"Estimated training seconds/epoch: {seconds * len(train_loader):.1f}")
                    print("Pilot loss", loss.item(), "peak GB", torch.cuda.max_memory_allocated()/1e9)
                    return

        scheduler.step()
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with torch.amp.autocast("cuda"):
                    logits = model(images)
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_total += labels.size(0)

        test_acc = val_correct / val_total
        best_acc = max(best_acc, test_acc)
        history.append(dict(epoch=epoch, train_loss=running_loss / total,
                            train_acc=correct / total, test_acc=test_acc,
                            lr=epoch_lr, seconds=time.perf_counter() - epoch_start))
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={running_loss / total:.4f} | "
            f"train_acc={correct / total:.4f} | "
            f"test_acc={test_acc:.4f} | "
            f"lr={epoch_lr:.6g} | seconds={history[-1]['seconds']:.1f}",
            flush=True,
        )

    elapsed = time.perf_counter() - start
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    result = vars(args).copy()
    result.update(
        gpu=torch.cuda.get_device_name(),
        torch_version=torch.__version__,
        timm_version=timm.__version__,
        train_size=len(train_ds),
        test_size=len(test_ds),
        history=history,
        final_test_acc=test_acc,
        best_test_acc=best_acc,
        elapsed_seconds=elapsed,
        peak_gpu_memory_gb=peak_gb,
    )
    out = f"results_{args.optimizer}_seed{args.seed}_e{args.epochs}.json"
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    out = Path(args.output_dir) / out
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print("Saved", out)
    print(f"Final accuracy {test_acc:.2%}, elapsed {elapsed:.1f}s")


if __name__ == "__main__":
    main()
