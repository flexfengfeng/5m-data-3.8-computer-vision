# Module 3.8: Computer Vision — Practice

**Important:** This practice uses Google Colab. Do NOT run on your local machine.

Open the practice Colab notebook from the course repository. Follow the progression from Tier 1 → Tier 2 → Tier 3.

---

## Overview

You'll progress from understanding images as data, to building a simple CNN, to applying transfer learning. Each tier builds on the previous one.

**Time allocation:**
- Tier 1: 25 minutes (read, understand, experiment)
- Tier 2: 25 minutes (fill blanks, modify code)
- Tier 3: 40 minutes (build from scratch, compare approaches)

---

## Tier 1: Guided — Image Processing & Simple CNN (25 minutes)

### Task: Understand Images and Train a Small CNN

You'll work with CIFAR-10 (60,000 small 32×32 RGB images, 10 classes: airplane, bird, cat, etc.).

### What You'll Do

1. **Load and visualise:** Load CIFAR-10, display a few sample images, inspect shapes
2. **Preprocess:** Normalise pixel values to 0-1 range
3. **Build a simple CNN:**
   - Conv layer 1: 32 filters, 3×3 kernel, ReLU
   - Pool layer 1: 2×2 max pool
   - Conv layer 2: 64 filters, 3×3 kernel, ReLU
   - Pool layer 2: 2×2 max pool
   - Flatten and fully connected: 128 neurons, then 10 (for 10 classes)
4. **Train:** 20 epochs with batch size 128
5. **Evaluate:** Report test accuracy
6. **Visualise:** Plot training and validation loss over epochs

### Code Structure in Notebook

The notebook provides:
- Complete data loading (CIFAR-10 automatic download)
- Preprocessing pipeline (normalisation, augmentation templates)
- Model architecture definition (don't modify)
- Training loop (fully written)
- Evaluation code (accuracy, loss curves)

### What to Learn

- How to work with image data in PyTorch
- How conv and pooling layers reduce spatial dimensions
- How normalisation affects training stability
- How to interpret CNN training curves

### Success Criteria

- Code runs without errors
- Training and validation loss both decrease
- Test accuracy ≥ 60% (CIFAR-10 is hard; 60% beats random guessing at 10%)
- You can explain one thing the CNN learned (e.g., "early layers detect edges")

---

## Tier 2: Partial — Add Data Augmentation (25 minutes)

### Task: Improve Generalisation with Augmentation

The simple CNN from Tier 1 achieves 60% but might be overfitting (training loss << validation loss). Add data augmentation to improve generalisation.

### What You'll Do

1. **Modify preprocessing:** Add random augmentations:
   - Random horizontal flip (50%)
   - Random rotation (±10 degrees)
   - Random crop to 32×32 (shift by up to 4 pixels)
2. **Retrain:** Run training for 20 epochs with augmented data
3. **Compare:** Plot training curves for both models (with and without augmentation)
4. **Analyse:** Does validation loss improve? Does overfitting gap shrink?

### Code Structure in Notebook

The notebook provides:
- Template for new augmentation pipeline with blanks
- Side-by-side training loop (train both models, compare history)
- Comparison plotting function

Key lines to fill in:
```python
augmented_transforms = transforms.Compose([
    transforms.RandomHorizontalFlip(p=_____),  # FILL: 0.5
    transforms.RandomRotation(degrees=_____),  # FILL: 10
    transforms.RandomCrop(size=_____, padding=_____),  # FILL: 32, 4
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5])
])
```

### What to Learn

- How data augmentation combats overfitting
- How to design reasonable augmentations (don't break the data semantics)
- How to compare models objectively (plot both histories)

### Success Criteria

- Model with augmentation trains without errors
- Validation loss improves (or overfitting gap shrinks)
- Test accuracy is competitive with or better than Tier 1
- You can explain why one augmentation helps more than others (e.g., horizontal flip mirrors objects but keeps them recognisable; vertical flip breaks gravity and hurts)

---

## Tier 3: Open — Transfer Learning vs. From Scratch (40 minutes)

### Task: Compare Transfer Learning and Training from Scratch

You'll build a classifier for a custom image dataset (flowers, food, or medical images — provided) and compare two approaches.

**Goal:** Demonstrate that transfer learning is faster and more accurate on limited data.

### What You'll Do

1. **Load custom dataset:** ~500-1000 images of flowers (or food), split into 5-10 classes

2. **Approach A: Train from scratch**
   - Build a small CNN (2-3 conv layers, 2 FC layers)
   - Train for 20 epochs
   - Record final test accuracy and training time

3. **Approach B: Transfer learning (fine-tuning)**
   - Load a pre-trained ResNet18
   - Freeze all layers except the final FC layer
   - Replace final layer for your number of classes
   - Train for 20 epochs (only final layer updates)
   - Record final test accuracy and training time

4. **Comparison:**
   - Plot training curves for both (same graph, different colours)
   - Create comparison table: Approach | Test Accuracy | Training Time | Overfitting Gap
   - Visualise confusion matrices for both

5. **Analysis:** Write 3-4 sentences explaining which is better and why

### Code Structure in Notebook

The notebook provides:
- Data loading for the custom dataset
- Model definitions (from-scratch CNN template, pre-trained ResNet template)
- Training loops for both approaches (with separate history tracking)
- Evaluation and plotting functions

You need to fill in:
- From-scratch CNN architecture
- Pre-trained model setup (freeze layers, replace final layer)
- Comparison analysis (written explanation)

### Stretch Goals (if you finish early)

- Try different freezing strategies: (a) freeze all, (b) freeze 50%, (c) unfreeze all. Which is best?
- Fine-tune multiple models: ResNet18, ResNet50, EfficientNetB0. Compare accuracy vs. training time.
- Visualise learned filters: Display what the first CNN layer learned (from scratch vs. pre-trained). Are pre-trained filters more structured?

### What to Learn

- How transfer learning leverages pre-trained knowledge
- Data efficiency: transfer learning wins on small datasets
- Speed: transfer learning trains faster (fewer parameters to update)
- Trade-offs: from-scratch allows complete specialisation; transfer learning is more stable

### Success Criteria

- Both models train without errors
- Training curves are smooth (not chaotic)
- Transfer learning achieves higher test accuracy than from-scratch (typically 75%+ vs. 50-60%)
- Comparison table is complete and clear
- Written analysis explains why transfer learning wins
- Code is readable with comments

---

## How to Use the Notebook

1. **Open the Colab notebook** from the course repository
2. **Run setup cells:** Imports, GPU check, dataset download
3. **Tier 1:** Read provided code, run all cells, observe results
4. **Take notes:** Loss curves, final metrics, observations
5. **Tier 2:** Modify augmentation code, rerun training, compare
6. **Tier 3:** Design CNN, set up pre-trained model, compare approaches
7. **Document:** Add markdown cells explaining your findings

---

## Common Issues and Solutions

**Issue: CUDA out of memory**
- Solution: Reduce batch size (128 → 64 → 32)
- Or: Reduce image size (32×32 → 16×16, though this loses information)

**Issue: Training loss not decreasing**
- Check learning rate (try 0.001 or 0.0001)
- Verify data normalisation (pixel values should be 0-1)
- Ensure batch size isn't too small (< 32 can be noisy)

**Issue: Validation loss diverges from training loss (overfitting)**
- Add more data augmentation
- Add dropout layers
- Reduce model size

**Issue: Transfer learning model training is slow**
- You may have accidentally left all layers unfrozen. Verify with:
  ```python
  for param in model.parameters():
      print(param.requires_grad)  # Should be mostly False
  ```

**Issue: Pre-trained model download is slow**
- First download takes ~1 minute. Subsequent runs are fast (cached).
- Run the pre-trained model cell before the lesson starts.

**Issue: Colab session times out**
- Save to Drive frequently: File → Save a copy in Drive
- Timeout usually happens after 90 minutes of inactivity

---

## Next Steps

After completing all three tiers:

1. Compare your two approaches (from-scratch vs. transfer learning)
2. Write a paragraph explaining when you'd use each (from-scratch for unlimited data and custom models; transfer learning for limited data and fast training)
3. Bring one observation to the next session (e.g., "Pre-trained model was 30% faster to train but achieved 85% accuracy vs. 55% from scratch")

---

## Deliverable Summary

By the end of practice:

- Tier 1: Working CNN trained on CIFAR-10, test accuracy reported
- Tier 2: Same CNN with data augmentation, compared to Tier 1
- Tier 3: Two models (from-scratch and transfer learning) compared on custom dataset

All three tiers should have:
- Clean, commented code
- Training/validation loss plots
- Final test accuracy reported
- Brief written analysis

Good luck! Computer vision is visual — seeing results in real-time is part of the fun.
