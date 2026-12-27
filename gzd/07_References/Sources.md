# 论文及官方代码来源说明

## 一、论文信息

论文名称：Cautious Optimizers

发表会议：ICLR 2026

论文链接：

https://arxiv.org/abs/2411.16085

重点阅读内容：

- Algorithm 1：Cautious Optimizer

- Algorithm 2：Cautious AdamW

- Section 3.1：2D Optimization Toy

- Figure 1：二维优化轨迹及收敛性能

- Figure 2：不同优化算法的收敛率热力图

- Appendix公式（13）：谨慎掩码变体

## 二、官方源码信息

官方仓库：

https://github.com/kyleliang919/C-Optim

分支：main

使用版本：

a506ee36dbcff48949f1924f31435d1da1a17b72

获取日期：2026年12月26日

获取方式：GitHub官方ZIP压缩包

开源协议：MIT License

Copyright (c) 2024 Kaizhao Liang

## 三、引用的官方源代码

01_CAdamW/official_coptim/c_adamw.py

01_CAdamW/official_coptim/opt_utils.py

01_CAdamW/official_coptim/LICENSE

以上文件保留官方原始内容。

## 四、二维优化实验复现说明

经检查，本次下载的官方仓库提供了C-AdamW、

C-Lion等优化器的实现及部分模型训练脚本，

但未发现直接对应论文第3.1节及Figure 1、

Figure 2的完整二维优化实验源代码。

因此，二维优化实验根据论文描述及数学公式，

使用NumPy和Matplotlib重新实现。

实验参数、收敛率估计方法、掩码实现方式及

与原论文存在的差异均在实验Notebook中记录。

## 五、AI辅助使用说明

使用ChatGPT辅助理解论文数学公式、生成及检查

二维实验代码、梳理官方源码结构、设计测试方案

及分析实验结果。

实验代码在本人本地计算机运行，

原始实验数据、图片及运行日志同步保留。

