"""Step 7 golden：用 python 的 l1_loss / ssim 复算损失与 dL/d(log_i)。"""
import sys
import numpy as np
import torch
sys.path.insert(0, ".")
from xray_gs.losses.ssim import l1_loss, l2_loss, ssim  # noqa: E402

MODE = sys.argv[1] if len(sys.argv) > 1 else "l1"
D = "/tmp/cpp_export"
logi = np.fromfile("/tmp/py7_logi.bin", dtype=np.float32).reshape(1, 1, 512, 512)
gt = np.fromfile(f"{D}/golden/raw/cam_0001.bin", dtype=np.float32).reshape(1, 1, 512, 512)

x = torch.from_numpy(logi.copy()).requires_grad_(True)
pred = torch.exp(-torch.clamp(x, 1e-3, 14.0))
g = torch.from_numpy(gt.copy())
gl = l1_loss(pred, g) if MODE == "l1" else l2_loss(pred, g)
sm = ssim(pred, g)
loss = gl + (1.0 - sm)
loss.backward()
np.array([loss.item(), gl.item(), sm.item()], dtype=np.float32).tofile("/tmp/py7_ref.bin")
np.ascontiguousarray(x.grad.numpy().ravel(), dtype=np.float32).tofile("/tmp/py7_dlogi.bin")
print(f"PY loss={loss.item():.8f} gray={gl.item():.8f} ssim={sm.item():.8f}")
