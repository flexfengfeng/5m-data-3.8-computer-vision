# Module 3.8: Computer Vision — Lesson

## Why This Matters

Imagine you're a radiologist examining an X-ray. Your eye doesn't absorb the entire image at once. Instead, it scans systematically:

1. First, you look for **edges and boundaries** — where does the organ end and background begin?
2. Then, you notice **textures and patterns** — is there unusual graininess?
3. Next, you recognise **shapes** — does this shape look like a normal heart or enlarged?
4. Finally, you make a **diagnosis** — combining all observations into a decision.

**Convolutional neural networks (CNNs) work exactly this way.** They don't process the entire image as a flat vector (like MLPs would). Instead, they scan with filters that detect progressively more complex patterns: edges → textures → shapes → objects → decisions.

This lesson covers how CNNs build this hierarchy of features, and why they're the standard for any vision task.

---

## Part 1: Image Processing Fundamentals (40 minutes)

### Images as Data: Pixels and Numbers

An image is just a **matrix of numbers**.

**Grayscale image:** Each pixel is a single number (0-255).
```
Dark pixel: 0
Mid-gray:   128
Bright:     255
```

A 28×28 grayscale image (like MNIST digits) is a 28×28 matrix with 784 numbers total.

**RGB image (color):** Each pixel is three numbers (R, G, B channels).
```
Pure red:   (255, 0, 0)
Lime green: (0, 255, 0)
Blue:       (0, 0, 255)
White:      (255, 255, 255)
```

A 224×224 RGB image is technically a 224×224×3 tensor — 150,528 numbers total.

**Why this matters:** A flat MLP would have 150,528 input neurons just for one image. For a 32×32×3 image, that's still 3,072 neurons. And MLPs ignore the spatial relationship between pixels (the pixel to your left is probably related to your color, but MLPs don't know that). CNNs fix this.

### Classical Operations: Grayscale & Edge Detection

Before deep learning, computer vision engineers used hand-crafted filters to detect features manually.

**Grayscale conversion:**
Average R, G, B channels to get one value:
```
Gray = 0.299*R + 0.587*G + 0.114*B
```

**Edge detection (Sobel filter):**
A Sobel filter is a small 3×3 matrix that slides across the image, looking for places where pixel brightness changes abruptly.

```
Horizontal edges:
[-1  0  1]
[-2  0  2]
[-1  0  1]

Vertical edges:
[-1 -2 -1]
[ 0  0  0]
[ 1  2  1]
```

When this filter crosses an edge (bright pixels next to dark), it produces a high value.

**Analogy:** Imagine tracing an outline of an object with a magnifying glass. You're sliding the glass across the image, highlighting places where the outline (edge) is.

**Why preprocessing matters:**
- **Normalisation:** Image pixel values (0-255) are huge compared to model weights. Normalise to 0-1 or apply ImageNet standard (mean subtraction, std division). This prevents numerical instability.
- **Augmentation:** Flip images horizontally, rotate slightly, crop sections. This artificially increases training data and helps the model generalise (a cat is a cat whether it's facing left or right).

### Quick Check: Part 1

**Q1: A color image is 224×224 pixels (RGB). How many individual numbers represent this image? What happens if you convert to grayscale?**

*Sample answer:* 224 × 224 × 3 = 150,528 numbers (RGB). Grayscale: 224 × 224 × 1 = 50,176 numbers. Converting to grayscale reduces data by 3x but loses color information (sometimes acceptable, sometimes critical).

**Q2: Describe in plain English what edge detection does. Give a real-world use case.**

*Sample answer:* Edge detection highlights boundaries between objects and background. Use case: In manufacturing, detect defects on products by finding unexpected edges (cracks, dents). In medical imaging, find organ boundaries for precise diagnosis.

**Q3: Why is normalising pixel values (dividing by 255 to get 0-1 range) important before feeding images into a neural network?**

*Sample answer:* Raw pixel values (0-255) are much larger than typical weight initialisation ranges. This causes numerical instability — gradients become huge or tiny, training becomes chaotic. Normalisation keeps all values in a consistent range, allowing stable training.

---

## Part 2: CNN Architecture (30 minutes)

### The Convolutional Layer: Pattern Detection

A convolutional layer is a filter (small matrix) that slides across the image, looking for patterns.

**Simple example: 3×3 filter detecting vertical edges**

```
Filter:
[-1  0  1]
[-1  0  1]
[-1  0  1]

As it slides across the image:
- Bright edge to left, dark to right: high output
- Uniform area: near-zero output
```

**What the network learns:**
Unlike hand-crafted Sobel filters, CNNs learn filters automatically during training. Early filters learn simple patterns (edges, textures). Deeper filters learn complex patterns (shapes, objects).

**Output shape:** If you slide a 3×3 filter across a 28×28 image with stride=1 (move 1 pixel at a time), output is 26×26 (because the filter can't fit past the edge).

**Padding:** To avoid shrinkage, add padding (pretend the image is surrounded by zeros). With padding, a 3×3 filter on a 28×28 image produces a 28×28 output.

### The Pooling Layer: Summarisation

After convolution, the output might be large. Pooling reduces spatial size while keeping important information.

**Max pooling (most common):**
Divide the image into 2×2 regions. Keep only the maximum value from each region.

```
Input (4×4):              Max Pool 2×2 output (2×2):
[1  2  7  8]              [2  8]
[3  4  9  10]             [5  9]
[5  6  11 12]
[7  8  13 14]
```

**Analogy:** Summarising a paragraph into one sentence. You're keeping the most important information (maximum activations) and discarding details.

**Why pooling helps:**
- Reduces computation (smaller images train faster)
- Provides translation invariance (a cat detected in the top-left is still a cat even if it shifts slightly)
- Forces the network to recognise patterns at multiple scales

### The Fully Connected Layer: Final Decision

After convolutions and pooling progressively extract features, the final layers are fully connected (like the MLPs you learned in Module 3.7).

These final layers ask: "Based on the features extracted, what's the final classification?"

**Typical CNN architecture:**
```
Input image (224×224×3)
    ↓
Conv layer 1 (outputs: 64×112×112)  [learns edges]
    ↓
Pool layer 1 (outputs: 64×56×56)
    ↓
Conv layer 2 (outputs: 128×56×56)   [learns textures/shapes]
    ↓
Pool layer 2 (outputs: 128×28×28)
    ↓
Flatten to vector (100k numbers)
    ↓
Fully Connected layer 1 (4096 neurons)
    ↓
Fully Connected layer 2 (1000 neurons)
    ↓
Output (10 neurons for 10 classes)
```

### Why CNNs Beat MLPs for Images

**Problem with MLPs:**
- 224×224×3 image = 150,528 input neurons
- If first hidden layer has 4,096 neurons, that's 150k × 4k = **600 million weights** just in the first layer
- Massive memory, slow training, prone to overfitting

**CNNs solve this:**
- Filters are small (3×3 or 5×5), shared across the image
- A 3×3 filter with 64 channels = only 3 × 3 × 3 × 64 = 1,728 parameters for the entire layer
- Translation invariance: the network recognises patterns anywhere in the image
- Hierarchical learning: shallow layers learn primitives, deep layers combine them

### Quick Check: Part 2

**Q1: A CNN has layers with output shapes: [32×112×112, 64×56×56, 128×28×28, 256×14×14]. What's happening to spatial dimensions and number of filters as you go deeper?**

*Sample answer:* Spatial dimensions shrink (112→56→28→14 due to pooling). Number of filters grow (32→64→128→256). Pattern: extract more abstract features from smaller spatial regions. Early layers detect simple, local patterns; deep layers detect complex, global patterns.

**Q2: What does the number of filters represent, and why do we have more filters in deeper layers?**

*Sample answer:* Each filter learns one type of pattern. With 32 filters, the layer can detect 32 different edge orientations or textures. Deeper layers have more filters because complex patterns require more variety. A single filter can't detect all possible shapes, so we add more.

**Q3: Why does a CNN trained on cats and dogs still learn useful features for recognising cars?**

*Sample answer:* Early CNN layers learn universal features: edges, corners, textures, basic shapes. These are useful for any object. A network trained on cats learns "how to detect curves", "how to recognise fur patterns", etc. — all transferable to cars (which have curved surfaces and textures). Later layers are task-specific (cat ears, dog noses), but earlier layers are generic.

---

## Part 3: Training a CNN (20 minutes)

### The Training Loop: Same as Module 3.7, Now with Images

```python
for epoch in range(num_epochs):
    for batch_images, batch_labels in train_loader:
        # 1. Forward pass: process batch of images
        predictions = model(batch_images)
        
        # 2. Compute loss
        loss = criterion(predictions, batch_labels)
        
        # 3. Backward pass: backpropagation through conv layers too
        optimizer.zero_grad()
        loss.backward()
        
        # 4. Update weights (now including all conv filters)
        optimizer.step()
```

**Key difference from Module 3.7:** The model contains convolutional layers, so backprop now updates filter weights, not just dense layer weights.

### Data Augmentation: Creating Synthetic Variations

Training data is limited. Augmentation artificially expands the dataset by applying random transformations.

```python
train_transforms = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),  # Flip left-right 50% of the time
    transforms.RandomRotation(degrees=15),    # Rotate up to 15 degrees
    transforms.ColorJitter(brightness=0.2),  # Vary brightness
    transforms.RandomCrop((224, 224)),        # Crop random 224×224 regions
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])
```

**Why augmentation helps:**
- **Increases training data:** Artificially turn 1000 images into 10,000 variations
- **Improves generalisation:** The model learns that a cat is a cat even if flipped or rotated
- **Reduces overfitting:** More variety in training prevents memorisation

**Real-world example:** In medical imaging, you might apply slight rotations and shifts, mimicking how a radiologist might view the same X-ray from slightly different angles.

### Quick Check: Part 3

**Q1: You train a CNN without data augmentation on 500 images. After training, test accuracy is 75%. You train the same model on 500 images + augmentation, and test accuracy is 82%. Why does augmentation help?**

*Sample answer:* Without augmentation, the network only sees 500 variations. With augmentation (flips, rotations, crops), it sees effectively 5,000 variations of the same 500 images. More training data = better generalisation. The model learns that a cat is recognisable in many orientations and crops, not just specific presentations.

**Q2: You're training a CNN on medical X-rays. Would you apply random brightness jitter (like in natural images)? Why or why not?**

*Sample answer:* Carefully. Brightness changes in medical images are meaningful (they might indicate a lesion). Random brightness jitter could obscure real medical signals. Better augmentations: slight rotations, small shifts (mimicking positioning variations), but avoid changes that hide diagnostic information.

---

## Part 4: Transfer Learning (50 minutes)

### The Problem: Limited Data

You have 500 product images to classify as defective or normal. Training a CNN from scratch requires thousands of images and days of GPU time.

**Solution: Transfer learning.** Borrow a model pre-trained on millions of images.

### Pre-trained Models: Standing on Giants' Shoulders

Models like ResNet, VGG, and EfficientNet were trained on ImageNet (14 million images, 1,000 object classes). They've seen virtually every type of edge, texture, shape, and object pattern.

**Early layers (learned from ImageNet):**
```
Layer 1: Detects edges, corners
Layer 2: Detects textures (fur, bark, scales)
Layer 3: Detects shapes (circles, rectangles)
Layer 4: Detects object parts (wheels, eyes, leaves)
```

These are universal — useful for any vision task.

**Late layers (task-specific):**
```
Layer 5: Detects specific objects (dogs, cars, birds)
Layer 6: Makes final classification (ImageNet's 1,000 classes)
```

These are specific to ImageNet's task and won't directly help with your product defect classification.

### Fine-tuning: Adapt Pre-trained Weights

**Strategy:** Keep early layers frozen (they're already good at detecting generic features). Retrain only the final layers on your task.

**Step 1: Load pre-trained model**
```python
import torchvision.models as models

model = models.resnet18(pretrained=True)
```

**Step 2: Freeze early layers**
```python
for param in model.parameters():
    param.requires_grad = False  # Don't update these weights
```

**Step 3: Replace final layer**
```python
# ResNet18 was trained on 1000 ImageNet classes
# Your task only has 2 classes (defective/normal)
model.fc = nn.Linear(512, 2)  # New output layer with 2 classes
```

**Step 4: Train only the new layer**
```python
optimizer = torch.optim.Adam([model.fc.parameters()], lr=0.001)
```

Now training is fast (only new weights to update) and data-efficient (early layers already know features).

### Why Transfer Learning Works: The Analogy

Imagine hiring a radiologist. Two options:

**Option A (training from scratch):** Hire a biology major with no medical experience. Train them for 5 years in medical school. Cost: huge, time: years.

**Option B (transfer learning):** Hire an experienced radiologist (trained on 10,000 X-rays). Give them 2 weeks of training on your specific rare disease. Cost: minimal, time: weeks.

**Transfer learning is Option B.** You start with a "radiologist" (pre-trained model) already skilled in general pattern recognition. Fine-tuning is like giving them specialised training.

### Advanced Fine-tuning: Gradual Unfreezing

Start with frozen early layers, then gradually unfreeze deeper layers as you train.

**Epoch 1-5:** Only train final layer (fast)
**Epoch 6-15:** Unfreeze last conv layer, train it too (slower, but fine-tune deeper patterns)
**Epoch 16-20:** Unfreeze all layers (full fine-tuning, risk of overfitting if not careful)

This is more advanced, but allows greater adaptation to your specific task.

### Quick Check: Part 4

**Q1: You have a dataset of 200 cat photos. You want to classify them as "sleeping" or "awake". Should you use a pre-trained model fine-tuned, or train from scratch?**

*Sample answer:* Definitely fine-tune. 200 images is too small to train from scratch (CNNs need thousands of images). A pre-trained model already knows "what a cat looks like", so you only need to fine-tune the final layers to learn "sleeping vs. awake" features (body position, eye openness, etc.). Fine-tuning will be fast and accurate.

**Q2: You're applying a pre-trained ResNet trained on natural images (ImageNet) to medical X-rays. The early layers detect edges and textures. Will these transfer well?**

*Sample answer:* Partially. Early layers will still detect edges effectively — edges are edges whether in nature photos or X-rays. But ImageNet is optimised for RGB colour images, while X-rays are grayscale. The model will work, but expect a slight performance drop. More importantly, later layers trained on natural objects (dogs, cars) won't transfer directly to anatomical structures. Fine-tuning deeper layers will be necessary.

**Q3: Why is transfer learning faster than training from scratch? Give two reasons.**

*Sample answer:* (1) Early layers don't need updating, so backpropagation is faster (fewer gradients to compute). (2) The model starts already good at detecting generic features, so it converges to high accuracy in fewer epochs. Combined: typically 5-10x speedup.

---

## Hackathon Lens 🔨

**Learning App Challenge:** Build an interactive tool that helps beginners understand computer vision.

Ideas:

1. **Live Image Classifier:** Webcam-based app that classifies objects in real-time. "Draw a digit and watch the model classify it" (using MNIST). As you draw, show the model's confidence changing.

2. **Filter Visualiser:** Show what each CNN layer "sees". Input an image, display outputs of layer 1 (edges), layer 2 (textures), etc. Help users understand the hierarchy of features.

3. **Transfer Learning Explorer:** Pick a pre-trained model, show how well it works on various datasets. Demonstrate that a model trained on dogs recognises cats too (transfer learning in action).

4. **Augmentation Viewer:** Show how data augmentation works. User uploads an image; app applies random flips, rotations, crops. Show that these variations all represent the same object.

5. **Edge Detection Explorer:** Interactive tool showing different edge detection filters (Sobel, Laplacian). User loads an image and applies different filters, seeing results in real-time.

Which excites you? Sketch it out and bring it to the next session!

---

## Bring to Next Session

- Your sketch or description of a hackathon idea
- Any questions about CNNs, pooling, or transfer learning
- One observation from experimenting with the practice notebook
