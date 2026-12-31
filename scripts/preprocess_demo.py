from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from skimage import transform
import torch

# Load image
img = np.array(Image.open("data/demo/img_demo.png"))

# Convert grayscale to three channels
img_rgb = np.repeat(img[:, :, None], 3, axis=-1)

# Resize for MedSAM
img_resized = transform.resize(
    img_rgb,
    (1024, 1024),
    order=3,
    preserve_range=True,
    anti_aliasing=True
).astype(np.uint8)

# Normalize pixel values
img_normalized = (
    img_resized - img_resized.min()
) / max(img_resized.max() - img_resized.min(), 1e-8)

# Convert to PyTorch tensor
tensor = torch.tensor(img_normalized).float()
tensor = tensor.permute(2, 0, 1).unsqueeze(0)
tensor = tensor.to("cuda")

print("Original shape:", img.shape)
print("RGB shape:", img_rgb.shape)
print("Resized shape:", img_resized.shape)
print("Normalized range:", img_normalized.min(),
      img_normalized.max())
print("Tensor shape:", tensor.shape)
print("Device:", tensor.device)

# Save preprocessed image
plt.imsave(
    "results/demo/preprocessed.png",
    img_normalized
)

print("Preprocessing successful!")
