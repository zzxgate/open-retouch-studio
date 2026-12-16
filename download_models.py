#!/usr/bin/env python
"""人脸模型下载入口（等价于 ``python -m retouch.model_download``）。

放在项目根目录，方便 Windows 一键脚本与新手直接运行，避免 ``-m`` 方式下
包初始化预先导入子模块产生的 runpy 警告。
"""

from __future__ import annotations

from retouch.model_download import main

if __name__ == "__main__":
    raise SystemExit(main())
