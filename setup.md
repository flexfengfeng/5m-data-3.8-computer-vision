# Module 3.8: Computer Vision — Google Colab Setup

This module uses Google Colab exclusively, just like Module 3.7. Setup is nearly identical, but we've added notes specific to computer vision tasks (loading image datasets, pre-trained models).

---

## Google Colab Setup (Review)

If you completed Module 3.7, you already know Colab. Quick review:

1. Go to **https://colab.research.google.com**
2. Sign in with your Google account
3. Click **File** → **Open notebook** → **GitHub** tab
4. Paste the course repository URL
5. Select the Module 3.8 notebook

---

## Enable GPU (Critical)

Computer vision models train on image data. Without GPU, training a CNN on 50k images would take hours.

**Enable GPU now:**

1. Click **Runtime** at the top
2. Click **Change runtime type**
3. Under "Hardware accelerator", select **GPU**
4. Click **Save**

The runtime will restart with GPU enabled.

---

## Smoke Test: Verify GPU and PyTorch

Run this code cell to confirm everything is set up:

```python
import torch
import torchvision
import numpy as np
from PIL import Image

# Check PyTorch and GPU
print(f"PyTorch version: {torch.__version__}")
print(f"TorchVision version: {torchvision.__version__}")
print(f"GPU available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU device: {torch.cuda.get_device_name(0)}")

# Check we can load a simple image
# (This confirms PIL and image processing libraries work)
print(f"PIL Image module available: {Image is not None}")
print(f"NumPy available: {np.__name__}")
```

**Expected output:**
```
PyTorch version: 2.x.x
TorchVision version: 0.x.x
GPU available: True
GPU device: Tesla K80 (or similar)
PIL Image module available: True
NumPy available: numpy
```

If `GPU available: False`, disconnect and reconnect the runtime (Runtime → Disconnect and delete runtime, then run a cell).

---

## Dataset Downloads: Automatic Handling

This module uses image datasets from PyTorch's `torchvision`:

- **CIFAR-10:** 60,000 small images (10 classes: airplane, bird, cat, etc.)
- **MNIST:** 70,000 grayscale digit images (but now we'll work with images properly)
- **Custom datasets:** Flowers, food items, medical images (depending on the lesson)

**Important:** When you first load a dataset, `torchvision.datasets` automatically downloads it to Colab's storage. This takes a minute or two but only happens once.

**Code pattern:**
```python
from torchvision import datasets, transforms

# First run: downloads dataset to Colab (takes ~1 minute)
train_dataset = datasets.CIFAR10(
    root='./data',
    train=True,
    download=True,  # Automatic download
    transform=transforms.ToTensor()
)
```

If you get a download error, it's usually temporary. Rerun the cell or wait a moment.

---

## Pre-trained Model Downloads

The transfer learning section uses pre-trained models (ResNet18, VGG16, etc.). These are ~50-100MB each and download automatically.

**First run (pre-trained model loading):**
```python
import torchvision.models as models

# Downloads ResNet18 weights (~50MB)
model = models.resnet18(pretrained=True)
```

**Best practice:** Run this cell before your lesson starts. It's slow on first run but only happens once.

---

## Memory Management: CUDA Out of Memory Errors

Computer vision models work with images, which are memory-intensive.

**If you see: "CUDA out of memory"**

1. **Reduce batch size:** Change `batch_size=256` to `batch_size=64` or smaller
2. **Reduce image size:** Work with 64×64 images instead of 256×256 if possible
3. **Reduce model size:** Use a smaller pre-trained model (ResNet18 instead of ResNet152)

Example:
```python
# BEFORE (might cause OOM)
batch_size = 256
image_size = 256

# AFTER (smaller, fits in GPU memory)
batch_size = 64
image_size = 128
```

If you're still hitting memory errors:
- Click **Runtime** → **Disconnect and delete runtime**
- Wait 30 seconds
- Reconnect by running a cell (GPU memory is freed)

---

## Image Processing Libraries

This module uses:
- **PIL/Pillow:** Load and manipulate images
- **NumPy:** Image arrays and matrix operations
- **Matplotlib:** Visualise images and plots
- **PyTorch:** Neural networks
- **TorchVision:** Pre-trained models and image datasets

All are pre-installed in Colab. No setup needed.

---

## Common Tasks: Code Patterns

### Load and Display an Image

```python
from PIL import Image
import matplotlib.pyplot as plt

# Load image
img = Image.open('path/to/image.jpg')

# Display
plt.imshow(img)
plt.axis('off')
plt.show()
```

### Normalise Image for Model

```python
import torchvision.transforms as transforms

# Images are 0-255, models expect 0-1
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),  # Convert to 0-1
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],  # ImageNet mean
        std=[0.229, 0.224, 0.225]    # ImageNet std
    )
])

# Apply to image
preprocessed = transform(img)
```

### Load Pre-trained Model

```python
import torchvision.models as models

# Download ResNet18 (50MB, one-time)
model = models.resnet18(pretrained=True)

# Move to GPU
model = model.cuda()

# Set to eval mode (disables dropout, batch norm updates)
model.eval()
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| "GPU available: False" | Runtime → Disconnect and delete → Run a cell to reconnect |
| "CUDA out of memory" | Reduce batch_size or image_size |
| Dataset download is slow | Wait — datasets are only downloaded once. Subsequent runs are fast. |
| Pre-trained model download fails | Check internet connection. Rerun the cell. |
| "ModuleNotFoundError: No module named 'torchvision'" | Unlikely in Colab, but run: `!pip install torchvision` |
| Colab session times out | Save to Drive frequently: File → Save a copy in Drive |

---

## Session Timeout Warning

Colab sessions disconnect after ~90 minutes of inactivity. **Save your work:**

1. **File** → **Save a copy in Drive** (creates a backup)
2. Or download: **File** → **Download** → **Download .ipynb**

---

## Next Steps

1. **Run the smoke test** above to confirm GPU is available
2. **Download the Notebook:** Open the Module 3.8 practice notebook from the GitHub link
3. **Start with Tier 1:** Read carefully, run all cells
4. You're ready for the lesson!

Good luck. Computer vision is visual — seeing results in real-time is part of the fun.
