# 🎨 Open Retouch Studio

一个可本地运行的开源人像精修工具，对标「像素蛋糕」类产品的核心工作流：
**一键自动校色、祛痘祛斑、高低频磨皮、美白红润、亮眼美牙、大眼瘦脸、调色滤镜、3D LUT、批量导出**，
并提供可拖动前后对比的网页界面与命令行。人脸五官由轻量 YuNet 关键点驱动。

> 所有图片均在本机处理，不上传服务器，适合对隐私敏感的人像与商拍素材。
>
> 本项目为独立开源实现，与「像素蛋糕」及相关厂商无任何关联或官方合作关系。

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Version](https://img.shields.io/badge/version-0.5.1-brightgreen)
![License](https://img.shields.io/badge/License-MIT-green)
![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen)

---

## ✨ 功能

| 模块 | 能力 |
| --- | --- |
| 一键校色 | 灰度世界白平衡 + 亮度百分位色阶 + 轻微饱和，强度可调、可与手动参数叠加 |
| 皮肤精修 | 祛痘祛斑（黑帽检测 + inpaint 修复）、经典保边磨皮 / 高低频自然磨皮、美白、红润 |
| 五官与脸型 | 牙齿美白、眼部提亮、大眼与瘦脸液化；亮眼 / 美牙 / 大眼按真实眼角、嘴角关键点定位 |
| 人脸定位 | **YuNet 5 关键点检测优先**（约 230KB，OpenCV DNN 直接推理），Haar 人脸框兜底，再结合 YCrCb 肤色建模；模型首次运行自动下载，缺失时自动降级 |
| 全局调色 | 亮度、对比度、饱和度、色温、带边缘阈值的 USM 锐化、暗角 |
| 风格 | 7 种一键滤镜 + 导入专业 `.cube` 3D LUT（强度可调，兼容 0~1 与 0~255 输入 / 输出域） |
| 网页界面 | 单张**拖动滑块前后对比**、参数一键重置、JSON 预设导入 / 导出、多图批量打包 |
| 批量处理 | 网页端多图打包下载（保留 PNG/JPG 等原扩展名），或用命令行处理整个文件夹 |
| 预设 | 全部参数可保存 / 加载为 JSON，方便统一出图风格 |
| 适配与兼容 | 祛斑 / 磨皮核半径随分辨率自适应；EXIF 自动转正；兼容灰度、RGBA 与 Windows 中文路径 |
| 可扩展 | 流水线模块化，预留 AI 抠图、人脸修复、超分模型接入位 |

> 亮眼、美牙与大眼使用 YuNet 的双眼 / 嘴角关键点定位；瘦脸因 5 点模型不含下颌轮廓，
> 仍按人脸框比例估算。**正对镜头、无遮挡的人脸效果最好**，建议小幅度调节。
> 后续接入更密的人脸关键点模型可进一步支持精准瘦脸与妆容。

---

## 🚀 快速开始

### 方式一：Windows 一键启动

双击项目根目录下的 `run.bat`，脚本会自动创建虚拟环境、安装依赖、预下载模型并启动界面。

### 方式二：手动安装

需要 Python 3.10 或更高版本。

```bash
cd open-retouch-studio

# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
# python3 -m venv .venv && source .venv/bin/activate

pip install -r requirements.txt
python app.py
```

启动后浏览器会自动打开 <http://127.0.0.1:7860>。

### 人脸模型下载

人脸检测模型（YuNet / Haar）**不随源码仓库提交**。首次使用人脸相关功能时，
程序会自动从 OpenCV 官方源下载（合计约 1.1MB），下载仅获取公开静态模型文件，
**不涉及任何照片上传**。也可以在安装依赖后手动预下载：

```bash
python download_models.py
# 等价命令：python -m retouch.model_download
```

- 离线 / 测试环境可设置环境变量 `ORS_NO_DOWNLOAD=1` 关闭自动下载，程序会降级为
  YCrCb 肤色检测与全局美颜，不会因缺模型而中断；
- 可自行把模型文件放到 `retouch/data/`，或用 `ORS_MODEL_DIR` 指定其它模型目录；
- 模型来源、下载地址与 SHA256 校验值见 [`retouch/data/README.md`](retouch/data/README.md)。

### 网页界面

- **单张精修**：上传照片后可先点「一键自动校色」，再细调参数，点击「生成预览」并拖动对比滑块；
- **参数预设**：在「参数预设」折叠区把当前参数导出为 JSON，或导入已有预设快速复用；
- **批量处理**：一次选择多张照片，使用同一组参数处理并下载 zip，输出保留原始扩展名。

> 界面顶部会显示当前人脸后端：YuNet 关键点 / Haar 人脸框 / 未找到模型。
> LUT 文件（`.cube`）属于本机路径，不写入跨机器分享的 JSON 预设；换电脑后重新选择即可。

### 命令行

```bash
# 一键校色 + 祛痘 + 高低频磨皮 + 日系滤镜
python cli.py photo.jpg -o result.jpg \
  --auto-color 60 --blemish 40 --smooth 45 --smooth-mode frequency \
  --whiten 20 --filter japanese

# 五官与脸型（建议小幅）
python cli.py face.jpg -o out.jpg --teeth 30 --eyes 25 \
  --eye-enlarge 20 --face-thin 15

# 应用 .cube LUT
python cli.py photo.jpg -o graded.jpg --lut film.cube --lut-strength 80

# 整个文件夹批量导出
python cli.py ./photos -o ./retouched --smooth 35 --filter natural

# 保存 / 加载预设
python cli.py photo.jpg -o out.jpg --smooth 40 --save-preset my.json
python cli.py ./photos -o ./out --preset my.json
```

常用参数（均可省略，默认强度为 0 / 不处理）：

| 分类 | 参数 | 范围 / 取值 |
| --- | --- | --- |
| 校色 | `--auto-color` | 0~100 |
| 色调 | `--brightness` `--contrast` `--saturation` `--temperature` | -100~100 |
| 质感 | `--sharpen` `--vignette` | 0~100 |
| 皮肤 | `--smooth` `--blemish` `--whiten` `--blush` | 0~100 |
| 磨皮算法 | `--smooth-mode` | `classic` / `frequency` |
| 五官 | `--teeth` `--eyes` `--eye-enlarge` `--face-thin` | 0~100 |
| 风格 | `--filter` | `none/natural/japanese/film/cool/warm/mono` |
| LUT | `--lut` `--lut-strength` | `.cube` 路径 / 0~100 |
| 输出 | `--quality` `--suffix` | JPEG 质量 / 文件名后缀 |
| 其他 | `--preset` `--save-preset` `--no-face-detect` | JSON 预设 / 开关 |

命令行显式传入的参数会覆盖预设中的同名值；指定的 `.cube` 文件若无法解析，
会在批量处理前直接报错退出，避免逐张重复失败。

---

## 🧩 项目结构

```
open-retouch-studio/
├── app.py                  # Gradio 网页界面（前后对比、预设、单张 + 批量）
├── cli.py                  # 命令行批量工具、预设与 LUT
├── download_models.py      # 人脸模型下载入口
├── requirements.txt
├── requirements-ai.txt     # 可选 AI 模型依赖（按需安装）
├── run.bat                 # Windows 一键启动（含模型预下载）
├── retouch/
│   ├── pipeline.py         # 流水线、参数校验、预设读写、LUT 缓存、通道归一化
│   ├── detect.py           # YuNet 关键点 + Haar 兜底 + 皮肤蒙版（缺模型自动下载）
│   ├── model_download.py   # 人脸模型下载、SHA256 校验、多源重试与离线开关
│   ├── portrait.py         # 磨皮 / 美白 / 红润与蒙版混合
│   ├── detail.py           # 祛痘、高低频平滑、亮眼、美牙（关键点 + 尺度自适应）
│   ├── liquify.py          # 大眼（关键点）/ 瘦脸局部液化
│   ├── color_lut.py        # .cube 3D LUT 解析、输入域兼容与三线性插值
│   ├── adjustments.py      # 自动校色 / 亮度对比 / 饱和 / 色温 / USM 锐化 / 暗角
│   ├── filters.py          # 一键滤镜预设
│   ├── io_utils.py         # EXIF 转正、中文路径读写、目录遍历
│   └── data/               # 模型目录（二进制不入库）与来源 / 校验说明
└── tests/
    ├── smoke_test.py         # 基础流水线 / 滤镜 / 中文路径
    ├── test_enhancements.py  # 祛痘 / 液化 / LUT / 预设等增强测试
    ├── test_color.py         # 自动校色 / 阈值锐化 / LUT 输入输出域
    ├── test_ui.py            # 界面对比回调 / 预设往返 / 批量格式
    ├── test_robustness.py    # 灰度/RGBA、分辨率自适应、坏 LUT 快速失败
    ├── test_landmarks.py     # YuNet 解析 / 坐标缩放 / 关键点 ROI
    └── test_model_download.py# 模型校验 / 目录覆盖 / 离线开关（不访问网络）
```

### 处理流水线

```
原图（EXIF 转正 / 通道归一化）
 → YuNet / Haar 人脸与关键点检测、皮肤蒙版（只计算一次）
 → 祛痘祛斑 → 磨皮 → 美白 → 红润
 → 美牙 → 亮眼 → 大眼 / 瘦脸液化
 → 自动校色 → 亮度对比度 → 饱和度 → 色温
 → 锐化 → 暗角 → 一键滤镜 → 3D LUT
 → 导出
```

---

## 🗺️ 路线图

当前版本以传统计算机视觉 + 轻量检测模型为主，优点是**体积小、CPU 可跑、可离线**。

已完成：

- [x] 一键自动校色（白平衡 / 色阶 / 轻饱和）与带阈值的自然锐化
- [x] `.cube` 3D LUT 导入、强度调节与 0~255 输入 / 输出域兼容
- [x] JSON 预设保存 / 加载（命令行与网页界面）
- [x] 大眼、瘦脸液化与祛痘、高低频磨皮、亮眼、美牙
- [x] EXIF 自动转正与中文路径
- [x] 网页端前后拖动对比、参数重置、预设导入导出
- [x] 批量导出保留原始扩展名
- [x] 处理核随分辨率自适应，兼容灰度 / RGBA，坏 LUT 快速失败
- [x] YuNet 5 关键点检测，亮眼 / 美牙 / 大眼按真实五官定位，Haar 兜底
- [x] 模型首次运行下载并做 SHA256 校验，支持离线开关与自定义模型目录

后续计划：

- [ ] 更密的人脸关键点（下颌 / 眉 / 唇轮廓），支持精准瘦脸与唇妆
- [ ] 接入 `rembg` / BiRefNet 实现抠图、换背景、证件照
- [ ] 接入 GFPGAN / CodeFormer 做 AI 人脸修复与低清增强
- [ ] 接入 Real-ESRGAN 做超分辨率
- [ ] 桌面安装包（exe / dmg）

可选 AI 依赖见 `requirements-ai.txt`（体积较大，需结合自身 Python 版本安装）。

---

## 📝 更新日志

### v0.5.1

- 人脸模型改为首次运行自动下载：多下载源、SHA256 校验、原子写入，
  新增 `download_models.py` 与 `python -m retouch.model_download` 预下载方式；
- 新增 `ORS_NO_DOWNLOAD` 离线开关与 `ORS_MODEL_DIR` 自定义模型目录；
- 仓库不再提交模型二进制，克隆体积更小；`run.bat` 安装依赖后自动预下载；
- 新增 `tests/test_model_download.py`。

### v0.5.0

- 新增「一键自动校色」：灰度世界白平衡 + LAB 亮度百分位色阶 + 轻微饱和，
  网页与 CLI（`--auto-color`）均可使用，默认关闭、强度可调；
- 锐化改为带边缘软阈值的小半径 USM，减少对磨皮后皮肤噪声的二次强化与白边光晕；
- `.cube` LUT 正确解析 `DOMAIN_MIN/MAX` 与 `LUT_3D_INPUT_RANGE`，
  并兼容部分软件导出的 0~255 整数输入 / 输出域；
- 新增 `tests/test_color.py`。

### v0.4.0

- 内置 YuNet 人脸检测模型（约 230KB，OpenCV DNN 推理，无需 onnxruntime / PyTorch），
  输出双眼、鼻尖、双嘴角 5 个关键点；Haar 自动降级为兜底；
- 亮眼、美牙、大眼改为按眼角 / 嘴角 / 眼距定位；界面显示当前检测后端。

### v0.3.0

- 网页端可拖动前后对比滑块、参数重置、JSON 预设导入导出；
- 批量导出保留原始扩展名；处理核随分辨率自适应；兼容灰度 / RGBA；CLI 校验 LUT。

### v0.2.0

- 新增祛痘祛斑、高低频磨皮、亮眼、美牙、大眼瘦脸液化与 `.cube` LUT；
- 支持 JSON 预设、EXIF 自动转正、中文路径与批量处理。

---

## 🙏 思路参考与致谢

本项目在产品形态与算法思路上参考了以下优秀开源项目（**未复制其业务代码**，
具体实现为本仓库独立编写；各项目名称、商标与许可证归原作者所有）：

- [pixpark/gpupixel](https://github.com/pixpark/gpupixel)：跨平台实时美颜（磨皮、美白、瘦脸、大眼）的功能组织方式
- [TencentARC/GFPGAN](https://github.com/TencentARC/GFPGAN)：AI 人脸修复方向
- [youngLBW/CRHD-3K（达摩院 ABPN 高清人像美肤）](https://github.com/youngLBW/CRHD-3K)：“定位 + 匀肤 / 去瑕疵 / 美白”的分层思路

人脸检测使用 OpenCV 的 YuNet 与 Haar 模型（来自
[OpenCV Zoo](https://github.com/opencv/opencv_zoo) 与 OpenCV 官方仓库，Apache-2.0）。
同时感谢 OpenCV、Gradio、Pillow 等基础开源生态。

---

## 🔒 隐私说明

程序完全在本地运行，不包含任何上报、埋点或照片上传逻辑。唯一的网络请求是
首次运行时从 OpenCV 官方源下载公开模型文件（可用 `ORS_NO_DOWNLOAD=1` 关闭）。
批量处理的图片仅写入你指定的输出目录。

---

## 🧪 自测

```bash
python tests/smoke_test.py
python tests/test_enhancements.py
python tests/test_color.py
python tests/test_ui.py
python tests/test_robustness.py
python tests/test_landmarks.py
python tests/test_model_download.py
```

分别验证基础流水线与中文路径、祛痘 / 液化 / LUT / 预设、色彩与 LUT 域、
界面回调与批量格式、通道兼容 / 分辨率自适应 / 异常输入、YuNet 解析与关键点定位，
以及模型下载的校验与降级逻辑。界面测试需要已安装 Gradio。

---

## 🤝 贡献

1. Fork 本仓库并新建分支；
2. 新增算法尽量保持 `uint8 BGR` 的输入输出约定，并补充测试；
3. 提交前运行上述测试脚本；
4. 发起 PR，说明改动与效果对比。

---

## 📄 开源协议

[MIT License](./LICENSE)。可自由使用、修改与商用，但请保留版权与许可声明。
YuNet / Haar 模型来自 OpenCV（Apache License 2.0），首次运行自动下载，
详见 [`retouch/data/README.md`](retouch/data/README.md)。
