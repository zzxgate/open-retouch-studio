"""Open Retouch Studio —— 本地运行的开源人像修图引擎。

所有图像均在本机处理，不会上传到任何服务器。
"""

from .pipeline import RetouchParams, process

__version__ = "0.5.1"
__all__ = ["RetouchParams", "process", "__version__"]
