"""Build ra HandControl.exe bằng PyInstaller.

    python build_exe.py              # tải model (nếu chưa có) rồi đóng gói kèm model
    python build_exe.py --no-model   # không bundle model (exe sẽ tự tải khi chạy lần đầu)
"""
import os
import subprocess
import sys

here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)
sys.path.insert(0, here)

args = [
    sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--onefile",
    "--name", "HandControl", "--collect-all", "mediapipe",
]
# bỏ các thư viện lớn không dùng để exe nhẹ và build nhanh
for m in ("torch", "torchvision", "tensorflow", "onnx", "onnxruntime", "sympy", "scipy", "pandas", "IPython", "tkinter"):
    args += ["--exclude-module", m]
args.append("main.py")
if "--no-model" not in sys.argv:
    from model_utils import get_model_path
    model = get_model_path(download=True)
    args += ["--add-data", f"{model}{os.pathsep}models"]

sys.exit(subprocess.call(args))
