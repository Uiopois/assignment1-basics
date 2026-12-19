import torch

# 打印版本，确认与项目要求一致
print("torch version:", torch.__version__)

# NVIDIA GPU：需要正确安装 CUDA 版 PyTorch 与驱动
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU name:", torch.cuda.get_device_name(0))

# Apple Silicon：常用 MPS 后端
print("MPS available:", torch.backends.mps.is_available())