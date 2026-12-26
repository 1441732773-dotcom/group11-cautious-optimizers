"""
C-AdamW官方源码兼容性适配脚本

复现人员：gzd
目标环境：PyTorch 2.6.0+cu118

原始代码：
https://github.com/kyleliang919/C-Optim

适配内容：
1. 保留官方原始文件。
2. 移除当前执行路径未使用的旧版批量更新函数。
3. 精简旧版函数依赖的PyTorch内部接口。
4. 调整辅助模块导入路径。
5. 保留官方当前优化器更新逻辑及测试函数。
"""

from pathlib import Path
from datetime import datetime
import ast


# 获取当前脚本所在目录
BASE_DIR = Path(__file__).resolve().parent

# 官方原始文件
SOURCE_FILE = (
    BASE_DIR / "official_coptim" / "c_adamw.py"
)

# 适配后文件
OUTPUT_FILE = BASE_DIR / "c_adamw_compat.py"

# 检查原始文件是否存在
if not SOURCE_FILE.exists():
    raise FileNotFoundError(
        f"未找到官方源码：{SOURCE_FILE}"
    )

# 读取官方代码
source = SOURCE_FILE.read_text(encoding="utf-8")

print("=" * 55)
print("C-AdamW官方源码兼容性适配")
print("=" * 55)

print("适配时间：", datetime.now())
print("原始文件：", SOURCE_FILE)

# 检查原始代码结构
assert "_to_scalar," in source
assert "def _multi_tensor_c_adam(" in source
assert "class AdamW(Optimizer):" in source

# 适配1：精简PyTorch内部接口导入
start = source.index(
    "from torch.optim.optimizer import ("
)

end = source.index(
    "from .opt_utils import ("
)

source = (
    source[:start]
    + "from torch.optim.optimizer import _get_scalar_dtype\n\n"
    + source[end:]
)

print("完成：精简PyTorch内部接口导入")

# 适配2：移除未使用的旧版批量更新函数
start = source.index(
    "def _multi_tensor_c_adam("
)

end = source.index(
    "@torch.compile(fullgraph=True)"
)

source = source[:start] + source[end:]

print("完成：移除未使用的旧版批量更新函数")

# 适配3：修改辅助模块导入方式
source = source.replace(
    "from .opt_utils import (",
    "from official_coptim.opt_utils import ("
)

print("完成：调整辅助模块导入路径")

# 适配4：取消生成器函数的torch.compile编译
# 当前PyTorch环境不支持该生成器的完整计算图编译
# 保留原始优化算法及异步任务处理逻辑

compile_target = (
    "@torch.compile(fullgraph=True)\n"
    "def c_adamw_update_foreach_async("
)

assert source.count(compile_target) == 1

source = source.replace(
    compile_target,
    "def c_adamw_update_foreach_async("
)

print("完成：取消生成器函数的编译加速")


# 添加代码来源说明
header = """# Adapted from kyleliang919/C-Optim
# Copyright (c) 2024 Kaizhao Liang
# MIT License: official_coptim/LICENSE
# Compatibility adaptation for PyTorch 2.6.0
# Original optimizer update logic retained.

"""

source = header + source

# 检查Python语法
ast.parse(source)

# 检查官方核心实现是否保留
assert "class AdamW(Optimizer):" in source

assert "def test_c_adamw():" in source

assert "def c_adamw_update_foreach_async(" in source

# 保存适配代码
OUTPUT_FILE.write_text(
    source,
    encoding="utf-8"
)

print("=" * 55)
print("兼容版本生成成功！")
print("输出文件：", OUTPUT_FILE)
print("Python语法检查通过！")
print("官方原始文件保持不变。")
print("=" * 55)