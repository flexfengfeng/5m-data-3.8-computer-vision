# Module 3.8: Computer Vision — Assignment

## Your Role

You are a **computer vision engineer at a retail company** building a product defect detection system. The company manufactures electronics, textiles, and appliances. Your team needs an automated system to:

1. Catch defects (cracks, discolouration, missing components, dents) before products ship
2. Speed up quality control (currently takes 5-10 minutes per product with human inspection)
3. Reduce false positives (flagging good products as defective wastes time)

This assignment has three exercises that build a complete defect detection pipeline.

---

## Exercise 1: Image Processing Pipeline (40 points)

### Task

Build a preprocessing pipeline that prepares raw product images for training. You'll explore how each preprocessing step affects the data.

### What to Build

Given a directory of product images (100-200 images, provided), create a pipeline that:

1. **Loads images** from disk
2. **Resizes** to uniform dimensions (256×256)
3. **Applies normalisation:** Scale pixel values to 0-1
4. **Applies augmentations (for training only):**
   - Random horizontal flip (50%)
   - Random rotation (±15 degrees)
   - Random brightness adjustment (±0.2)
   - Random crop to 224×224
5. **Saves preprocessed images** (optional, for inspection)

### Code Structure

```python
# 1. Load and explore
def load_image_dataset(image_dir):
    """Load all images from directory, return as tensor array"""
    # IMPLEMENT

# 2. Preprocessing pipeline
train_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.2),
    transforms.RandomCrop((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5])
])

# For validation/test (no augmentation, just resize + normalise)
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5])
])

# 3. Apply to dataset
class ProductImageDataset(torch.utils.data.Dataset):
    """Custom dataset for product images"""
    def __init__(self, image_dir, transform=None):
        # IMPLEMENT

# 4. Visualise before/after
def visualise_transformations(image_path, transform, num_augmentations=5):
    """Load one image, apply augmentation multiple times, display"""
    # IMPLEMENT
```

### What to Report

1. **Preprocessing steps:** For each step (resize, normalise, augment), explain:
   - What it does in plain English
   - Why it matters for model training
   - How it affects the data (e.g., normalisation shrinks pixel range from 0-255 to -1 to 1)

2. **Visualisation:** Show:
   - Original image
   - Same image after 5 different random augmentations
   - Caption explaining what changed in each augmented version

3. **Dataset statistics:** Report:
   - Total images in dataset
   - Image shape before/after resize
   - Pixel value ranges before/after normalisation

### What to Explain (Plain English)

In a markdown cell:

1. **Why normalisation is critical:** Without it, what would happen to training?
2. **Why augmentation helps:** What benefit does random cropping provide compared to just resizing?
3. **Train vs. validation transforms:** Why do you apply augmentation to training data but not validation data?

### Success Criteria

- Pipeline loads all images without errors
- Resize and normalisation work correctly
- Augmentations are visibly different (not so extreme that images become unrecognisable)
- Visualisation clearly shows before/after and augmentation effects
- Explanations are clear and show understanding

### Rubric (40 points)

| Criterion | Points |
|-----------|--------|
| Pipeline loads and preprocesses images | 10 |
| Normalisation and augmentation correct | 10 |
| Visualisation clear and informative | 10 |
| Explanations (normalisation, augmentation, train vs. val) | 10 |

---

## Exercise 2: CNN from Scratch (50 points)

### Task

Build a CNN to classify product images as "defective" or "normal". You'll implement training, evaluation, and error analysis.

### What to Build

**Model specification:**
- Input: 224×224 RGB images (preprocessed)
- Architecture: You design it
  - Suggestion: 2-3 conv layers (32-128 filters), 2-3 pooling layers, 1-2 FC layers
  - Use ReLU activation in hidden layers, Sigmoid in output (binary classification)
- Loss: BCEWithLogitsLoss (binary cross-entropy)
- Optimizer: Adam
- Train for 30 epochs (or until validation loss plateaus)

**Dataset:** Provided defect dataset (~400-600 images, 50/50 split defective/normal), split into train/val/test (60/20/20)

### Code Structure

```python
# 1. Define CNN architecture
class ProductDefectCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # IMPLEMENT: 2-3 conv layers + pooling + FC layers

    def forward(self, x):
        # IMPLEMENT: data flow through layers

# 2. Data loading
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32)

# 3. Training loop
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = nn.BCEWithLogitsLoss()

train_losses, val_losses = [], []
for epoch in range(30):
    # IMPLEMENT: forward pass, loss, backward, update
    # Track train_loss and val_loss

# 4. Evaluation on test set
test_accuracy = evaluate(model, test_loader)
test_precision, test_recall = compute_metrics(model, test_loader)
confusion_matrix = compute_confusion_matrix(model, test_loader)

# 5. Visualisation
plot_training_curves(train_losses, val_losses)
plot_confusion_matrix(confusion_matrix)
```

### What to Report

1. **Test metrics:**
   - Accuracy
   - Precision (of defective class: TP / (TP + FP))
   - Recall (of defective class: TP / (TP + FN))
   - F1 score

2. **Loss curves:** Plot showing training and validation loss over epochs

3. **Confusion matrix:** 2×2 table:
   - Rows: True label (defective/normal)
   - Columns: Predicted label (defective/normal)

4. **Architecture summary:** List layers, parameter count, receptive field size

### What to Explain (Plain English)

In markdown cells:

1. **Architecture choice:** Why did you choose this depth/width? Would a bigger network be better?

2. **Overfitting diagnosis:** Is the model overfitting? How can you tell from loss curves?
   - If overfitting: What fixes would you try? (dropout, L2 regularisation, more data)
   - If not: Is the model large enough?

3. **Real-world consequence — Precision vs. Recall:**
   - Precision: "Of products we flagged as defective, how many actually are?" High precision = fewer false alarms (good for cost).
   - Recall: "Of actual defects, how many did we catch?" High recall = few missed defects (good for quality).
   - **Question:** In manufacturing, which is more important? Explain your reasoning.
   - **Sample answer:** Recall is often more important. Missing a defect that reaches a customer is worse than flagging a good product (it just needs re-inspection). But it depends on company risk tolerance.

### Success Criteria

- Model trains without errors
- Loss curves are smooth (no wild oscillation)
- Test accuracy ≥ 70% (binary classification, random = 50%)
- Metrics (precision, recall, F1) computed and reported
- Confusion matrix shows interpretable patterns
- Explanations address overfitting and real-world trade-offs

### Rubric (50 points)

| Criterion | Points |
|-----------|--------|
| Model architecture implemented and trains | 12 |
| Test metrics computed (accuracy, precision, recall, F1) | 10 |
| Loss curves visualised and interpreted | 8 |
| Confusion matrix computed and explained | 8 |
| Overfitting analysis clear and accurate | 7 |
| Real-world implications explained | 5 |

---

## Exercise 3: Transfer Learning Comparison (60 points)

### Task

Compare your CNN from scratch (Exercise 2) with a transfer learning approach using a pre-trained ResNet18. Determine which is better for your defect detection task.

### What to Build

**Approach A: From scratch (Exercise 2 model)**
- Train for 30 epochs
- Record: final test accuracy, training time, overfitting metrics

**Approach B: Transfer learning (fine-tuning)**
- Load pre-trained ResNet18
- Freeze all layers except final classification layer
- Replace final layer with binary classifier (defective/normal)
- Train only the final layer for 30 epochs
- Record: final test accuracy, training time, overfitting metrics

### Code Structure

```python
# APPROACH A: From Scratch (reuse Exercise 2 model and training)
model_scratch = ProductDefectCNN()
# Train (code from Exercise 2)
# Evaluate on test set

# APPROACH B: Transfer Learning
import torchvision.models as models

model_transfer = models.resnet18(pretrained=True)

# Freeze all layers
for param in model_transfer.parameters():
    param.requires_grad = False

# Replace final layer (ResNet18 has 512 features, we need 1 output for binary classification)
model_transfer.fc = nn.Linear(512, 1)

# Only train the final layer
optimizer = torch.optim.Adam(model_transfer.fc.parameters(), lr=0.001)

# Train for 30 epochs (same as from-scratch model)

# Evaluate on test set
```

### What to Report

1. **Comparison table:**

| Metric | From Scratch | Transfer Learning |
|--------|--------------|-------------------|
| Test Accuracy | XX% | XX% |
| Training Time (seconds) | XXX | XXX |
| Overfitting Gap | X% | X% |
| Final Epoch Loss | X.XX | X.XX |

Note: Overfitting Gap = max(validation_loss) - min(validation_loss)

2. **Training curves:** Plot training and validation loss for both models on the same graph (use different colours, legend)

3. **Test metrics comparison:**
   - Accuracy, precision, recall, F1 for both models
   - Which model catches more defects? Which has fewer false alarms?

### What to Explain (Plain English)

In markdown cells:

1. **Transfer learning advantage:** Why is transfer learning faster to train? (fewer parameters updating)

2. **Which model is better?** Consider:
   - Accuracy
   - Training speed
   - Overfitting (which generalises better?)
   - Precision vs. recall (which is more important for your use case?)

3. **Recommendation to engineering team (3-4 sentences):**
   - Which model would you deploy?
   - Why?
   - What's the trade-off?
   - How would you validate performance in production?

Sample recommendation: "We recommend the transfer learning model. It achieves 88% accuracy (vs. 76% from scratch) in half the training time and shows less overfitting. The pre-trained ResNet18 already knows how to detect object edges and shapes, which transfer directly to detecting defects. We'd deploy this model and measure false alarm rate weekly in production to ensure it catches real defects."

### Success Criteria

- Both models train without errors
- Training curves are smooth and interpretable
- Transfer learning achieves higher accuracy or better generalisation than from scratch
- Comparison table is complete and accurate
- Recommendation is concrete and justified
- Explanations show understanding of transfer learning benefits and trade-offs

### Rubric (60 points)

| Criterion | Points |
|-----------|--------|
| Both models implemented and trained | 12 |
| Comparison metrics computed (accuracy, time, overfitting) | 12 |
| Training curves visualised clearly | 10 |
| Transfer learning advantage explained | 10 |
| Model comparison analysis (which is better, why) | 10 |
| Recommendation to engineering team (3-4 sentences, concrete) | 6 |

---

## Overall Submission Checklist

Before submitting, verify:

- [ ] Exercise 1: Preprocessing pipeline works, visualisations show before/after, explanations clear
- [ ] Exercise 2: CNN trains, test accuracy > 70%, loss curves smooth, confusion matrix computed, overfitting and real-world trade-offs discussed
- [ ] Exercise 3: Both models trained, comparison table complete, transfer learning advantage explained, recommendation written
- [ ] All code is readable with comments explaining key steps
- [ ] All plots have labels (axes, title, legend)
- [ ] All plain English explanations use analogies where helpful and avoid heavy math

---

## Grading Scale

| Score | Grade |
|-------|-------|
| 140-150 | A+ |
| 130-139 | A |
| 120-129 | B+ |
| 110-119 | B |
| 100-109 | C+ |
| 90-99 | C |
| < 90 | Needs revision |

---

## Tips for Success

1. **Start with Tier 1 of the practice notebook:** Verify your environment (Colab, GPU, datasets) works before diving into the assignment.

2. **Build incrementally:** Get Tier 1 working before moving to Tier 2. Don't try to do everything at once.

3. **Save often:** Colab sessions time out. Save your notebook to Drive every 30 minutes.

4. **Read error messages:** If code fails, the error message usually tells you exactly what's wrong.

5. **Visualise everything:** Loss curves, confusion matrices, and sample images make problems obvious.

6. **Test on small data first:** Before running on the full dataset, test your code on 20 images to catch bugs early.

7. **Document as you go:** Write explanations while you're thinking about the problem, not at the end.

---

## Questions?

If you're stuck:
1. Review the practice notebook — it contains working examples of similar tasks
2. Reread the lesson.md for concepts you're unsure about
3. Visualise your data and models (plots reveal problems)
4. Start with the simplest version and add complexity incrementally
5. Ask in the course forum or office hours

Good luck! Building a real defect detection system is challenging and rewarding. You're learning computer vision applied to a real problem.
