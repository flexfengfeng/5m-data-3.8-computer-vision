# Module 3.8: Computer Vision — Notebook Suggestions

This document provides suggestions for structuring and enhancing the Colab notebooks for Module 3.8 (Computer Vision). Each section covers one notebook or related set of notebooks, with recommendations for scenario context, pause-and-think moments, improved comments, and interactive exercises.

---

## Notebook 1: Image Processing & Classical Techniques

### Scenario Context Cell (at the top)

Add a narrative scenario cell before any code:

```markdown
## Real-World Context: Manufacturing Quality Control

Your factory produces circuit boards at scale. Every board must be inspected for 
manufacturing defects: solder bridges (unwanted connections), missing components, 
burnt areas. Currently, a human inspector spends 5-10 minutes per board. With 
1,000 boards per day, that's 80+ inspector-hours. Bottleneck.

Before jumping to deep learning, you need to understand the fundamentals: 
how computers see images, and what patterns matter for defect detection.

In this notebook, you'll:
1. Load and visualise circuit board images
2. Apply classical preprocessing (grayscale, edge detection, normalisation)
3. Build intuition for why each step matters
4. Prepare data for deep learning

By the end, you'll understand how pixels become features.
```

### Pause and Think: Before Edge Detection Section

Before introducing edge detection, add:

```markdown
## Pause and Think: What Patterns Matter?

You're given a raw circuit board image (256×256×3 RGB, thousands of numbers).
A solder defect is a blob of metal where it shouldn't be.

**Your Turn:** If you were a human inspector, what visual signals would you use to spot a solder blob?
(Pause here — don't read the answer.)

**Answer:** You'd look for:
- Edges: A solder blob has sharp boundaries with the board
- Colour: Solder is silver/grey, distinct from the board's green
- Texture: Solder is shiny, different reflectance

Edge detection automates the first signal (edges). Let's implement it.
```

### Improved Comments on Image Operations

Replace generic comments with narratives:

```python
# BEFORE:
# img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

# AFTER:
# Convert RGB to grayscale: average the three colour channels
# A circuit board defect (solder blob) is visible in grayscale because the blob
# has different brightness than the board, even without colour information
# This reduces data by 3x (RGB triplets → single values) without losing key defect signals
img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
```

```python
# BEFORE:
# edges = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)

# AFTER:
# Sobel edge detection: slide a 3×3 filter across the grayscale image
# The filter looks for places where brightness changes abruptly (edges)
# A solder blob has sharp edges; the board is relatively uniform
# Output: high values at edges, near-zero in uniform areas
edges = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
```

```python
# BEFORE:
# normalized = img / 255.0

# AFTER:
# Normalise pixel values from 0-255 to 0-1 range
# Why? Neural networks expect inputs in a consistent range
# Raw pixel values (0-255) are huge compared to weight initialisation
# This causes training instability (gradients explode or vanish)
# After normalisation, all features are on the same scale
normalized = img / 255.0
```

### Try It Yourself: Apply Different Filters

Add an interactive exploration cell:

```markdown
## Try It Yourself: Compare Edge Detection Methods

The code below applies Sobel edge detection. Try other filters and compare.

Your task:
1. Modify the code to use Laplacian edge detection: `cv2.Laplacian(gray, cv2.CV_64F)`
2. Compare the outputs: which highlights the solder blob better?
3. **Question:** Why might Laplacian (second derivative) show edges differently than Sobel (first derivative)?

Hint: Sobel detects the direction of largest brightness change. 
Laplacian detects where the brightness change is strongest (magnitude of curvature).

Practical insight: For defect detection, which is more useful?
```

---

## Notebook 2: CNN Architecture & Training

### Scenario Context Cell

```markdown
## Real-World Context: Medical Image Analysis

You're a radiologist's assistant at a hospital. Doctors need to classify chest X-rays 
as normal or showing pneumonia. With 50+ X-rays per day, the bottleneck is diagnostic time.

A deep learning system could help: scan the X-ray, highlight suspicious regions, 
provide a preliminary diagnosis. This doesn't replace the doctor's judgment but 
speeds up triage and catches easy cases automatically.

In this notebook, you'll build a CNN to classify X-rays. Unlike classical methods 
(edge detection, thresholding), the CNN learns patterns automatically from thousands 
of examples.

Key insight: CNNs learn hierarchical patterns. Early layers detect edges (how the 
CNN sees pixel-level details), later layers detect structures (how it recognises organs).
```

### Pause and Think: Before Convolution Output Shape Calculation

Before diving into shapes, add:

```markdown
## Pause and Think: How Does Spatial Dimension Change?

You have a 256×256 image and apply a 3×3 convolution filter.

**Your Turn:** If the filter slides across the image (1 pixel at a time) and can't go 
past the edge, what's the output size?

(Think about it: the filter's centre needs to stay on the image.)

**Answer:** 
- Filter starts at position (1, 1) (needs 1-pixel border on all sides)
- Filter ends at position (254, 254) (needs 1-pixel border on the right and bottom)
- Output size: (256 - 2) × (256 - 2) = 254×254

**Question:** What if we use padding (pretend the image is surrounded by zeros)?
- With 1-pixel padding: output size = 256×256 (same size!)
- This is useful: we don't want spatial dimensions to shrink after every conv layer

**In code:**
```python
# Without padding: output shrinks
conv = nn.Conv2d(3, 32, kernel_size=3, padding=0)  # Output: 254×254

# With padding: output same size
conv = nn.Conv2d(3, 32, kernel_size=3, padding=1)  # Output: 256×256
```
```

### Comments on Convolution in Plain English

Replace technical comments with narrative:

```python
# BEFORE:
# x = self.conv1(x)
# x = self.relu(x)
# x = self.maxpool(x)

# AFTER:
# Convolutional layer: slide 32 filters (each 3×3) across the image
# Each filter detects one type of pattern (edges, textures, etc.)
# Output: 32 feature maps showing where each pattern appears
x = self.conv1(x)  # Output shape: (batch, 32 channels, 256, 256)

# ReLU activation: set negative values to 0, keep positives
# This introduces non-linearity, allowing the network to learn complex patterns
x = self.relu(x)

# Max pooling: divide the feature maps into 2×2 regions, keep the maximum
# Why? Summarise and reduce spatial dimensions
# Example: if a pattern is detected in region (0-1, 0-1), max pooling keeps it
# This also provides translation invariance: pattern works anywhere in the 2×2 region
x = self.maxpool(x)  # Output shape: (batch, 32 channels, 128, 128) [halved]
```

### Try It Yourself: Add a Convolutional Layer

Add an exercise:

```markdown
## Try It Yourself: Deepen the Network

The current CNN has 2 convolutional layers. Add a third layer and observe:
- Does training converge faster or slower?
- Does test accuracy improve?
- Does overfitting (training loss << validation loss) increase?

Steps:
1. Create a new model class `DeeperCNN` with 3 conv layers (32 → 64 → 128 filters)
2. Train it for 20 epochs alongside the original 2-layer model
3. Plot training curves together
4. Compare test accuracy

**Observation question:** When would a deeper network help? When would it hurt?

Hint: Depth helps when patterns are hierarchical (edges → shapes → objects). 
It hurts on simple tasks or with limited data (overfitting risk).
```

---

## Notebook 3: Data Augmentation & Training Loop

### Scenario Context Cell

```markdown
## Real-World Context: Product Classification at Scale

You work at an e-commerce company. Users upload photos of products (clothes, furniture, 
electronics). Your team needs to auto-categorise these images (shirt, pants, chair, etc.) 
to improve search and recommendations.

The challenge: users upload photos from different angles, lighting, and backgrounds. 
Your model needs to recognise a "shirt" whether it's on a hanger, worn by a model, 
photographed in sunlight or indoors.

Data augmentation is the trick: you artificially create variations of training images 
(rotations, crops, brightness changes). This teaches the model that a shirt is still 
a shirt even if viewed differently.

In this notebook, you'll see the dramatic effect of augmentation on generalisation.
```

### Pause and Think: Before Designing Augmentations

Before showing augmentation code, add:

```markdown
## Pause and Think: Which Augmentations Make Sense?

You're training a shirt classifier. Which augmentations help, and which hurt?

Consider:
1. Random horizontal flip: Flip the shirt image left-to-right
2. Random rotation: Rotate the shirt up to 90 degrees
3. Random zoom: Zoom in or out on the shirt
4. Random colour jitter: Slightly change brightness or hue

**Your Turn:** For each, decide: (a) helps the model generalise, (b) breaks the task

**Answers:**
1. **Horizontal flip: HELPS.** A shirt is still a shirt whether facing left or right.
2. **90-degree rotation: HURTS.** A shirt rotated 90 degrees is sideways. That's not realistic.
3. **Zoom: HELPS.** Users photograph shirts from different distances.
4. **Colour jitter: HELPS.** Different lighting conditions change a shirt's appearance.

**Key insight:** Augmentations should reflect real variations in the problem, not break the semantic meaning of the data.
```

### Comments on Training Loop with Augmentation

```python
# BEFORE:
for epoch in range(num_epochs):
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

# AFTER:
for epoch in range(num_epochs):
    # Process training data in batches
    # Note: train_loader applies random augmentations to each image
    # This means the model never sees the exact same image twice (unless epochs > training set size)
    for images, labels in train_loader:
        # Each image in this batch has been randomly augmented:
        # - Possibly flipped horizontally
        # - Possibly cropped to a random region
        # - Possibly rotated slightly
        # The labels are unchanged (a cropped shirt is still a shirt)
        
        # Forward pass: make predictions on augmented images
        optimizer.zero_grad()
        outputs = model(images)
        
        # Compute loss: how wrong are we?
        loss = criterion(outputs, labels)
        
        # Backward pass and update
        loss.backward()
        optimizer.step()
```

### Try It Yourself: Ablate Augmentations

Add an exercise:

```markdown
## Try It Yourself: Which Augmentation Matters Most?

Train three models with different augmentations:
- Model A: No augmentation (baseline)
- Model B: Only horizontal flip
- Model C: Horizontal flip + random crop + colour jitter

Steps:
1. Train all three for 20 epochs
2. Plot training and validation curves for all three
3. Compare test accuracy

**Questions:**
- Which augmentation improves generalisation the most?
- Does combining multiple augmentations help more than one alone?
- Is there a point where too much augmentation hurts?

Insight: More augmentation isn't always better. If you rotate images 90 degrees 
or distort them beyond recognition, you're adding noise instead of useful variation.
```

---

## Notebook 4: Transfer Learning & Pre-trained Models

### Scenario Context Cell

```markdown
## Real-World Context: Wildlife Conservation

You're working with a conservation NGO tracking endangered animals in protected forests. 
Camera traps (motion-triggered cameras) capture thousands of images daily. Your team needs 
to identify which images contain endangered species (to track population) vs. common animals 
(deer, birds, etc.) vs. empty frames.

The challenge: you have only 200 labelled images of the endangered species. Training a CNN 
from scratch requires thousands of images and weeks of GPU time. Not feasible.

Solution: Transfer learning. Use a pre-trained model (trained on millions of ImageNet images, 
including many animals). Fine-tune it on your 200 images. Training takes hours, not weeks. 
Accuracy is excellent because the model already knows "what animals look like."

In this notebook, you'll implement transfer learning and see the dramatic speed and accuracy gains.
```

### Pause and Think: Before Freezing Layers

Before showing which layers to freeze, add:

```markdown
## Pause and Think: Which Layers Should We Freeze?

A ResNet18 has 18 layers. Which should we freeze during fine-tuning?

**Layers 1-5:** Detect edges, corners, basic textures
**Layers 6-10:** Combine those into shapes, patterns
**Layers 11-15:** Recognise parts of objects (animal legs, eyes, etc.)
**Layers 16-18:** Make final decisions ("this is a dog vs. a cat")

For wildlife camera traps, you want to identify endangered species.

**Your Turn:** Which layers can we reuse from ImageNet? Which must we retrain?

**Answer:** 
- Reuse layers 1-10: Edges and shapes are universal. An endangered feline has the same edges as a domestic cat.
- Freeze layers 11-15 for now: They learned animal parts from ImageNet (eyes, legs). These transfer partially.
- Definitely retrain layer 16-18: ImageNet's final layers classify dogs, cats, birds. Your task is different.

**Strategy:** Freeze all layers, retrain only layer 18 (final classifier). 
If accuracy plateaus, unfreeze layers 15-18 and retrain together.
```

### Comments Explaining Transfer Learning Benefits

```python
# BEFORE:
# model = models.resnet18(pretrained=True)
# for param in model.parameters():
#     param.requires_grad = False
# model.fc = nn.Linear(512, 10)

# AFTER:
# Load ResNet18 pre-trained on ImageNet (14 million images, 1000 classes)
# This model already spent thousands of GPU-hours learning to detect patterns
# You can reuse this for free (pre-trained weights are public)
model = models.resnet18(pretrained=True)

# Freeze all layers: don't update weights during training
# Why? Keep the learned patterns intact. If you update them randomly, you lose knowledge.
for param in model.parameters():
    param.requires_grad = False

# Replace the final layer (ImageNet's 1000 classes → your task's 10 classes)
# This is a fresh layer with random weights, ready to learn your task
model.fc = nn.Linear(512, 10)

# Now only train the final layer
# Gradient descent updates only model.fc weights, not the frozen earlier layers
optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.001)

# Benefit: 
# - Training is 100x faster (fewer weights to update)
# - Converges with less data (frozen layers already know features)
# - Less overfitting (frozen layers act as regularisation)
```

### Try It Yourself: Fine-tuning Comparison

Add an exercise:

```markdown
## Try It Yourself: Gradual Unfreezing

The code above freezes all layers and trains only the final layer. 
What if you unfreeze deeper layers too?

Implement three strategies:
- **Frozen:** All layers frozen, train final layer only (current code)
- **Unfreeze last block:** Freeze layers 1-14, train layers 15-18
- **Full fine-tune:** Unfreeze all layers, train everything (with lower learning rate)

Steps:
1. Train three models with each strategy for 20 epochs
2. Plot training curves together
3. Compare test accuracy

**Questions:**
- Does unfreezing more layers improve accuracy?
- Does full fine-tuning overfit more easily?
- Is there a sweet spot (unfreeze some layers but not all)?

Insight: Transfer learning is a spectrum. Frozen = safe but limited. 
Full fine-tune = flexible but risky (can destroy pre-trained knowledge). 
Partial unfreezing = balanced.
```

---

## General Suggestions Across All Notebooks

### 1. Visualisation of Feature Learning

Show what the network learns at each layer:

```markdown
## Visualise What Each Layer Learned

```python
# Extract intermediate layer outputs (activations)
# Show what each layer detects

# Layer 1 filters: Look like edges and corners (Gabor filters)
# Layer 5 filters: Look like textures and object parts
# Layer 15 filters: Look like semantic objects (animal faces, etc.)

# Visualise using layer_outputs = hook intermediate features
# Display 16 filters from layer 1, layer 5, layer 15
# Caption: "As we go deeper, filters detect more complex patterns"
```

### 2. Common Pitfalls and Debugging

Add a troubleshooting cell in each notebook:

```markdown
## Troubleshooting: Common Issues

**Issue: "CUDA out of memory"**
- Reduce batch size (256 → 128 → 64)
- Reduce image size (224 → 128)
- Delete unused variables to free GPU memory

**Issue: "Training loss not decreasing"**
- Check data normalisation (pixel values should be 0-1)
- Verify learning rate (try 0.001 → 0.0001 or 0.01)
- Ensure augmentation isn't too aggressive (unrecognisable images hurt training)

**Issue: "Overfitting: training loss << validation loss"**
- Add data augmentation
- Add dropout layers
- Reduce model size
- Use regularisation (L2 weight decay)
```

### 3. Plain English Interpretation Cells

After every major training run, add:

```markdown
## Interpretation: What Does This Result Mean?

Our model achieved:
- Training accuracy: 95%
- Validation accuracy: 78%
- Test accuracy: 76%

**What's happening?** The 17% gap between training and validation suggests overfitting. 
The model learned the training set very well but doesn't generalise.

**Next steps:** Add augmentation, dropout, or regularisation to reduce overfitting.
```

### 4. Dataset and Model Statistics

Show in a clear summary:

```markdown
## Model Summary

```
Architecture: ResNet18 (fine-tuned)
Total parameters: 11.7M
Trainable parameters (after freezing): 512

Input: 224×224×3
Output: 10 classes

Training time: 5 minutes per epoch (on GPU)
```

Frozen layers: Layers 0-15 (preserved from ImageNet training)
Fine-tuned layers: Final classification layer (16-18)
```

### 5. Checklist at End of Each Notebook

End with:

```markdown
## Checklist: Before Moving to Next Notebook

- [ ] All code cells ran without errors
- [ ] Training curves show expected patterns (loss decreasing, no wild oscillation)
- [ ] Test metrics are reasonable for the task
- [ ] You can explain one thing the model learned (e.g., "Early layers detect edges")
- [ ] You tried at least one "Try It Yourself" exercise
- [ ] You have one question to ask at the next session
```

---

## Summary

These suggestions aim to make the CV notebooks:
1. **Contextual:** Every code snippet is grounded in a real problem (quality control, medical imaging, conservation)
2. **Reflective:** "Pause and Think" moments prevent mindless execution
3. **Clear:** Comments explain the "why" and real-world consequence
4. **Interactive:** "Try It Yourself" sections encourage experimentation
5. **Interpretable:** Results are visualised and explained in plain language

Implement these suggestions, and learners will understand not just how to build CNNs, but when to use them and how to debug when things go wrong.
