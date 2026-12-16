# 模型目录

人脸检测模型**不直接提交到 Git 仓库**（第三方二进制体积与分发许可考虑）。
首次运行人脸相关功能时，程序会通过 `retouch/model_download.py` 从 OpenCV
官方来源自动下载到本目录，并校验 SHA256；下载只获取公开静态文件，不涉及
任何用户照片上传。

## 手动预下载

安装依赖后可主动执行：

```bash
python download_models.py
```

也可以只下载其中一个：

```bash
python download_models.py face_detection_yunet_2023mar.onnx
```

- 离线 / 测试环境设置 `ORS_NO_DOWNLOAD=1` 可关闭自动下载，程序会降级为
  YCrCb 肤色检测与全局美颜，不会因缺模型而中断。
- 也可以自行把下列模型文件放到本目录，或用环境变量 `ORS_MODEL_DIR`
  指定其它存放目录。

## face_detection_yunet_2023mar.onnx（优先使用）

- 用途：YuNet 人脸检测，输出人脸框与 5 个关键点（双眼、鼻尖、双嘴角），
  用于亮眼、美牙、大眼的精准定位。
- 大小：约 227 KB。
- 来源：OpenCV Zoo
  <https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet>
- 下载地址：
  <https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx>
- 许可：Apache License 2.0（OpenCV）。
- SHA256：`8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`
- 说明：通过 OpenCV 自带的 DNN 模块加载，**不需要 onnxruntime 或 PyTorch**。
  若文件缺失、下载失败或加载失败，程序自动回退到下面的 Haar 模型。

## haarcascade_frontalface_default.xml（兜底）

- 用途：正面人脸检测，用于把磨皮 / 美白 / 红润限制在人脸皮肤区域，
  并在没有关键点时按人脸框比例估算五官位置。
- 来源：OpenCV 官方仓库 `data/haarcascades`
  <https://github.com/opencv/opencv/tree/4.x/data/haarcascades>
- 下载地址：
  <https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/haarcascade_frontalface_default.xml>
- 许可：Apache License 2.0（OpenCV）。
- SHA256：`0f7d4527844eb514d4a4948e822da90fbb16a34a0bbbbc6adc6498747a5aafb0`
- 说明：`opencv-python` 通常已在包内附带该模型；若仍缺失且自动下载被关闭，
  程序会降级为 YCrCb 肤色检测 / 收敛后的全局美颜，五官与液化功能安全跳过。
