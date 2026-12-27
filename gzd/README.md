# Cautious Optimizers 论文复现

## 1. 项目基本信息

- 课程名称：机器学习

- 论文名称：CAUTIOUS OPTIMIZERS: IMPROVING TRAINING WITH ONE LINE OF CODE

- 发表会议：ICLR 2026

- 负责人：gzd

- 官方代码：https://github.com/kyleliang919/C-Optim

## 2. 个人分工

- C-AdamW 核心算法实现

- C-AdamW 正确性测试

- 二维优化实验复现（Section 3.1）

- 实验结果可视化与差异分析

- 个人实验日志及环境记录整理

## 3. 项目目录
| 目录 | 内容 |
|------|------|
| 01_CAdamW | C-AdamW 优化器实现 |
| 02_Correctness_Test | 优化器正确性测试 |
| 03_2D_Experiment | 二维优化实验 |
| 04_Results | 实验数据及可视化结果 |
| 05_Logs | 环境信息、运行日志及实验截图 |

| 07_References | 论文及代码来源说明 |

## 4. 二维实验环境

- Python 3.11.8

- NumPy 1.26.4

- Matplotlib 3.8.3

- Pandas 2.3.3

- Jupyter Notebook 7.1.1

## 5. 复现说明

本项目参考论文原文及作者公开的官方代码开展复现。

## 公开版说明

本目录按个人仓库提交顺序迁入，姓名使用 gzd 代称。未包含截图、个人文档及 Notebook 输出。实验产物见 04_Results，脱敏日志见 05_Logs/Experiment。ChatGPT 辅助代码生成、异常分析和文档整理。

在本目录下运行二维实验。使用 Python 3.11，执行 `python -m pip install -r requirements.txt notebook==7.1.1`，再执行 `python -m notebook`，打开 03_2D_Experiment/toy_2d.ipynb 顺序运行。复跑会更新结果文件。图 1 与图 2 为近似复现，图 2 的纵轴为两倍实际学习率。

C-AdamW 测试使用 PyTorch 2.6.0+cu118。在本目录运行 `python 01_CAdamW/build_compat.py` 和 `python 02_Correctness_Test/test_c_adamw.py`。作者原始代码及 MIT 许可证见 01_CAdamW/official_coptim。该测试未验证小组主脚本使用的 timm 优化器。
