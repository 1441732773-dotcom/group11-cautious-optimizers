# C-AdamW优化器复现及兼容性适配

## 1. 官方代码来源

论文：Cautious Optimizers，ICLR 2026

官方仓库：

https://github.com/kyleliang919/C-Optim

源代码版本：

a506ee36dbcff48949f1924f31435d1da1a17b72

开源协议：MIT License

原作者代码及许可证保存在official_coptim目录，

原始文件未进行修改。

## 2. 实验环境

- Python 3.11

- PyTorch 2.6.0+cu118

- CUDA 11.8

- Windows

- GPU计算

## 3. 文件说明

| 文件 | 用途 |

|---|---|

| official_coptim/c_adamw.py | 官方优化器源码 |

| official_coptim/opt_utils.py | 官方辅助代码 |

| official_coptim/LICENSE | 官方开源许可证 |

| build_compat.py | 兼容性适配脚本 |

| c_adamw_compat.py | 自动生成的兼容版本 |

| requirements.txt | PyTorch依赖版本 |

## 4. 兼容性问题及解决方法

### 4.1 PyTorch内部接口缺失

原始代码导入过程中出现以下错误：

ImportError: cannot import name '_to_scalar'

通过检查源码调用关系，移除当前执行路径未使用的

旧版批量更新函数，并精简相关内部接口依赖。

### 4.2 TorchDynamo生成器编译问题

优化器执行参数更新时出现以下错误：

torch._dynamo.exc.Unsupported: generator

取消异步更新函数的torch.compile装饰器，

采用普通PyTorch执行方式。

保留作者当前优化器的动量计算、二阶矩计算、

谨慎掩码、掩码归一化及参数更新逻辑。

## 5. 运行方式

在项目根目录执行以下命令生成兼容版本：

python 01_CAdamW/build_compat.py

在安装对应PyTorch版本的环境中执行测试：

python 02_Correctness_Test/test_c_adamw.py

## 6. 优化器调用示例

以下示例以项目根目录作为工作目录。

```python

import sys

sys.path.insert(0, "01_CAdamW")

from c_adamw_compat import AdamW as CAdamW

optimizer = CAdamW(

    model.parameters(),

    lr=0.001,

    betas=(0.9, 0.999),

    eps=1e-6,

    weight_decay=0.0,

    foreach=True,

    no_deprecation_warning=True

)
```
