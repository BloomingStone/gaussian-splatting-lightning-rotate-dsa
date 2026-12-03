"""损失子包。"""

from .image_loss import compute_loss
from .ssim import l1_loss, l2_loss, ssim

__all__ = ["compute_loss", "ssim", "l1_loss", "l2_loss"]
