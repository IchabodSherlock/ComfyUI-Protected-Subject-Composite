# Protected Subject Composite

[中文（默认）](README.md) · MIT

Composite aligned frames using a per-frame subject matte and optional foreground holdout. Outside-matte tensor pixels remain original before encoding. The optional OpenCV tracker propagates a supplied seed using forward/backward flow; split and reseed on failure. This is not a segmenter, identity model or automatic face swap.

## Install and check

Clone this repository into ComfyUI's `custom_nodes` directory, then restart an idle instance. Look under `shot tools`. From the repository run `python smoke_test.py` with ComfyUI's Python. Tests use synthetic tensors, not production media. No network calls, weights or private project data are included. Released as a production utility, not a claim of invention.
