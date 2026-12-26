"""
C-AdamW正确性测试

实验人员：gzd
论文：Cautious Optimizers
测试对象：基于官方源码生成的C-AdamW兼容版本

测试范围：
1. 同方向更新
2. 方向冲突屏蔽
3. 全部屏蔽及数值稳定性
4. 掩码归一化
5. 多步数值一致性
"""

import sys
import csv
import math
import time
from pathlib import Path
from datetime import datetime

import torch


# 项目根目录
ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(
    0,
    str(ROOT / "01_CAdamW")
)

# 导入官方兼容版本
from c_adamw_compat import AdamW as CAdamW


# 实验参数
LR = 0.01
BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-6

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

torch.manual_seed(42)

results = []


def create_optimizer():

    """创建二维测试参数及优化器"""

    param = torch.nn.Parameter(
        torch.tensor(
            [1.0, 1.0],
            dtype=torch.float32,
            device=DEVICE
        )
    )

    optimizer = CAdamW(
        [param],
        lr=LR,
        betas=(BETA1, BETA2),
        eps=EPS,
        weight_decay=0.0,
        foreach=True,
        no_deprecation_warning=True
    )

    return param, optimizer


def update(param, optimizer, grad):

    """手动设置梯度并执行一次参数更新"""

    param.grad = torch.tensor(
        grad,
        dtype=param.dtype,
        device=param.device
    )

    before = param.detach().clone()

    optimizer.step()

    after = param.detach().clone()

    optimizer.zero_grad()

    return before, after


def record(name, passed, detail):

    """记录测试结果"""

    status = "PASS" if passed else "FAIL"

    results.append({
        "Test": name,
        "Status": status,
        "Detail": detail
    })

    print(f"[{status}] {name}")
    print(detail)
    print("-" * 60)


print("=" * 60)
print("C-AdamW Correctness Tests")
print("=" * 60)

print("Researcher: gzd")
print("Date:", datetime.now())
print("PyTorch:", torch.__version__)
print("Device:", DEVICE)
print("Learning Rate:", LR)
print("Betas:", (BETA1, BETA2))
print("Epsilon:", EPS)
print("Weight Decay: 0")

print("=" * 60)

start_time = time.perf_counter()


# =================================================
# Test 1：同方向更新测试
# =================================================

param, optimizer = create_optimizer()

before, after = update(
    param,
    optimizer,
    [1.0, 1.0]
)

passed = bool(torch.all(after < before))

record(
    "Test 1: Aligned Update",
    passed,
    f"Before={before.tolist()}, After={after.tolist()}"
)


# =================================================
# Test 2：方向冲突屏蔽测试
# =================================================

param, optimizer = create_optimizer()

# 第一次更新，建立正向历史动量
update(param, optimizer, [1.0, 1.0])

# 第一维梯度变为负，但动量仍为正
before, after = update(
    param,
    optimizer,
    [-0.1, 1.0]
)

passed = bool(
    (after[0] == before[0]) and
    (after[1] < before[1])
)

record(
    "Test 2: Direction Conflict",
    passed,
    f"Before={before.tolist()}, After={after.tolist()}"
)


# =================================================
# Test 3：全部屏蔽测试
# =================================================

param, optimizer = create_optimizer()

update(param, optimizer, [1.0, 1.0])

before, after = update(
    param,
    optimizer,
    [-0.1, -0.1]
)

passed = bool(
    torch.equal(before, after)
    and torch.isfinite(after).all()
)

record(
    "Test 3: Full Mask Stability",
    passed,
    f"Before={before.tolist()}, After={after.tolist()}"
)


# =================================================
# Test 4：掩码归一化测试
# =================================================

param, optimizer = create_optimizer()

update(param, optimizer, [1.0, 1.0])

before, after = update(
    param,
    optimizer,
    [-0.1, 1.0]
)

# 原始掩码为[0,1]
# 归一化后掩码为[0,2]

actual_change = abs(
    (after[1] - before[1]).item()
)

expected_change = 2 * LR / (1 + EPS)

error = abs(actual_change - expected_change)

passed = error < 1e-6

record(
    "Test 4: Mask Normalization",
    passed,
    f"Expected={expected_change:.10f}, "
    f"Actual={actual_change:.10f}, "
    f"Error={error:.10e}"
)


# =================================================
# Test 5：独立公式多步一致性测试
# =================================================

param, optimizer = create_optimizer()

# 使用Python浮点数独立计算期望结果
w = [1.0, 1.0]
m = [0.0, 0.0]
v = [0.0, 0.0]

gradient_sequence = [

    [1.0, 1.0],
    [-0.1, 1.0],
    [-0.1, -0.1],
    [-2.0, 0.5],
    [0.8, -0.2]

]

max_error = 0.0

for step, grad in enumerate(
    gradient_sequence,
    start=1
):

    # 官方优化器更新
    before, after = update(
        param,
        optimizer,
        grad
    )

    # 独立计算一阶矩及二阶矩
    for i in range(2):

        m[i] = (
            BETA1 * m[i] +
            (1 - BETA1) * grad[i]
        )

        v[i] = (
            BETA2 * v[i] +
            (1 - BETA2) * grad[i] ** 2
        )

    # 计算谨慎掩码
    mask = [
        1.0 if m[i] * grad[i] > 0 else 0.0
        for i in range(2)
    ]

    # 掩码归一化
    mean_mask = max(
        sum(mask) / len(mask),
        1e-3
    )

    # 根据公式独立计算参数
    for i in range(2):

        m_hat = m[i] / (1 - BETA1 ** step)

        v_hat = v[i] / (1 - BETA2 ** step)

        w[i] -= (

            LR *
            m_hat /
            (math.sqrt(v_hat) + EPS) *
            mask[i] / mean_mask

        )

    # 对比实际结果和理论计算结果
    actual = after.tolist()

    if not all(math.isfinite(x) for x in actual):
        max_error = float("inf")
        break

    step_error = max(
        abs(actual[i] - w[i])
        for i in range(2)
    )

    max_error = max(max_error, step_error)

    print(
        f"Step {step}: "
        f"Mask={mask}, "
        f"Max Error={step_error:.10e}"
    )


passed = max_error < 1e-5

record(
    "Test 5: Multi-step Numerical Consistency",
    passed,
    f"Maximum absolute error={max_error:.10e}"
)


# =================================================
# 汇总及保存
# =================================================

elapsed = time.perf_counter() - start_time

passed_count = sum(
    item["Status"] == "PASS"
    for item in results
)

print("=" * 60)
print("Test Summary")
print("=" * 60)

print("Total Tests:", len(results))
print("Passed:", passed_count)
print("Failed:", len(results) - passed_count)
print(f"Running Time: {elapsed:.6f} s")


# 保存CSV
output_path = (
    ROOT /
    "02_Correctness_Test" /
    "test_results.csv"
)

with open(
    output_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "Test",
            "Status",
            "Detail"
        ]
    )

    writer.writeheader()
    writer.writerows(results)


print("Results saved:", output_path)
print("=" * 60)

if passed_count != len(results):
    raise SystemExit(1)