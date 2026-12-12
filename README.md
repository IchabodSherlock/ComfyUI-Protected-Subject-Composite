# 保留遮挡的局部替换合成

[English](README.en.md) · MIT

只改目标区域；移动的手或前景遮挡可用第二层遮罩保住。

## 使用

输入同尺寸、同帧数、已经对齐的原片和生成片，以及逐帧主体遮罩（1=换）。可选 holdout 遮罩（1=保留原片）；不带音频。另带 Track Seed Mask，单镜内用首帧遮罩和双向光流跟踪。跟踪需要 OpenCV（cv2）；主合成只需 PyTorch。

## 安装和自测

在 ComfyUI 的 `custom_nodes` 目录执行：

```sh
git clone https://github.com/IchabodSherlock/ComfyUI-Protected-Subject-Composite.git
```

重启空闲的 ComfyUI，在 `shot tools` 分类查找。在同一 Python 环境进入本仓库执行 `python smoke_test.py`，只用合成数据，不需要模型或网络。

## 边界

默认不猜人、不跨镜、不自动换脸。遮罩外的张量像素不变，不保证重新编码后逐字节不变。光流不是分割器；遮挡、交叉、快速转身会漂，低可信时报出帧号，应分段重新给遮罩。

本工具为解决制作中的具体问题而整理，不主张首创。无云端调用、人物素材或项目配置。
