# Module 3.8: Computer Vision — Studies (45-60 minutes)

Complete these three tasks before the next session. Each takes about 20 minutes. Work through them in order.

---

## Task 1: Image as Data & Classical Processing (20 minutes)

### Scenario

You're a data scientist at a manufacturing company. The quality control team currently has humans visually inspecting products on the assembly line, checking for defects (cracks, discolouration, missing components). This is slow and inconsistent — some defects are missed, others are false alarms.

You're tasked with building an automated computer vision system to replace manual inspection. Before training a deep learning model, you need to understand how images work as data and what classical preprocessing steps might help.

### Mini-Exercise 1A: Image Dimensions and Data

A product inspection system captures images at 256×256 pixels in RGB colour.

**Question:** How many individual numbers represent one image? What happens if the system switches to grayscale?

**Sample Answer:**

RGB image: 256 × 256 × 3 channels = 196,608 numbers per image.

Grayscale: 256 × 256 × 1 channel = 65,536 numbers per image.

Grayscale reduces data by 3x. Trade-off: colour information (discolouration defects) is lost, but edges and shapes (cracks, missing parts) are preserved. For defect detection, grayscale might be sufficient if colour isn't diagnostic.

Real-world choice: If the company's defects manifest as colour changes (rust, chemical burns), use RGB. If defects are shape/edge based (cracks, dents), grayscale is faster and simpler.

### Mini-Exercise 1B: Edge Detection Use Case

**Question:** Describe in plain English what edge detection does and give one manufacturing quality control use case.

**Sample Answer:**

Edge detection identifies boundaries — places where pixel brightness changes abruptly. It highlights the outlines of objects and their features.

Manufacturing use case: Detecting cracks on a product. A crack is a sharp boundary between intact material and the crack itself. Running an edge detection filter (like Sobel) across the product image highlights cracks as bright lines. The system can then flag products with cracks for removal.

Other uses: Detecting missing components (edge of a screw hole should be round; if the edge is jagged or missing, the screw is absent). Detecting paint drips (unexpected edges on a smooth surface).

### Reflection: Image Normalisation

**Question:** Why is normalising pixel values (scaling from 0-255 to 0-1) important before feeding images into a neural network?

**Sample Answer:**

Raw pixel values (0-255) are much larger than typical neural network weight initialisation (usually -0.1 to 0.1). This mismatch causes problems:

1. **Large gradient values:** When backpropagation computes gradients, they become huge, causing weight updates to overshoot (training becomes unstable).

2. **Dead neurons:** With large inputs and small initial weights, neurons receive huge weighted sums, leading to extreme activation values. If using ReLU, many neurons "die" (always output 0).

3. **Numerical instability:** Exponentiation (in sigmoid, softmax) can overflow or underflow.

**Solution:** Normalise pixel values to 0-1 (divide by 255) or standardise to mean=0, std=1. This keeps all values in a reasonable range, allowing stable gradient descent and faster convergence.

**Real impact:** A model trained on normalised data converges in 10 epochs; without normalisation, it might need 100+ epochs or diverge entirely.

---

## Task 2: CNN Architecture (20 minutes)

### Scenario

You're presenting the computer vision system to your manager (non-technical, but smart). They ask: "How does this deep learning thing work? What are these 'convolution' and 'pooling' layers you keep mentioning?"

You need to explain CNNs in language a non-technical person understands, with concrete analogies from manufacturing.

### Mini-Exercise 2A: Match Analogies to CNN Components

**Question:** Match each CNN component to an analogy. Explain briefly.

CNN components:
- Convolutional layer
- Pooling layer
- Fully connected layer

Analogies:
- (A) A quality inspector summarising key findings from each section of a product into a brief report
- (B) An automated scanner reading through each part of a product, looking for specific defect patterns (cracks, discolouration, dents)
- (C) The final decision: "Based on the report, is this product acceptable or defective?"

**Sample Answer:**

**Convolutional layer → (B) Automated scanner**
- Reason: A convolution filter slides across the image like a scanner, looking for specific patterns (cracks, discolouration). Each filter detects one type of defect pattern. Multiple filters detect multiple patterns.

**Pooling layer → (A) Summary report**
- Reason: After scanning, there's a lot of detail. Pooling reduces this to essentials (max pooling keeps only the most important findings). It's like summarising: "Cracks detected in region 5, dents in region 8" instead of listing every pixel.

**Fully connected layer → (C) Final decision**
- Reason: After detailed analysis (conv + pool), the final layers combine all findings into a single decision: "This product passes" or "Reject for defects."

### Mini-Exercise 2B: Layer Output Shapes

A CNN processes product images with these layer outputs:
```
Input: 256×256×3
Conv1: 256×256×32    (32 filters, no spatial shrinkage)
Pool1: 128×128×32    (2×2 pooling)
Conv2: 128×128×64    (64 filters)
Pool2: 64×64×64      (2×2 pooling)
Conv3: 64×64×128     (128 filters)
Pool3: 32×32×128     (2×2 pooling)
```

**Question:** What's happening to spatial dimensions and number of filters as you go deeper? Why?

**Sample Answer:**

**Spatial dimensions:** Shrinking (256→128→64→32). Pooling reduces dimensions by 2x each time.

**Number of filters:** Growing (3→32→64→128). More filters detect more patterns.

**Why this pattern:**

Early layers (large spatial, few filters): Scan the entire product in detail. Filters learn simple patterns (edges, textures, basic defects).

Mid layers (medium spatial, medium filters): Combine simple patterns. Filters learn complex defects (patterns of cracks, combinations of discolouration).

Deep layers (small spatial, many filters): Abstract, global decisions. Filters learn "does this region look defective overall?"

**Analogy:** Like a manager delegating. First, frontline inspectors check every detail (large spatial, simple filters). Then, team leads combine findings (medium spatial, complex filters). Finally, the manager makes a yes/no decision (small spatial, many expert filters).

### Reflection: Transfer Learning in Context

**Question:** Why does a CNN trained on ImageNet (natural images: animals, vehicles, plants) still learn useful features for detecting product defects?

**Sample Answer:**

Early layers learn universal features:
- Edges (detected the same way whether it's an animal's outline or a crack)
- Corners and junctions (in nature photos and products alike)
- Textures (fur looks similar to cloth; wood grain similar to scratches)
- Curves and lines (shapes are shapes)

These are generic — useful for any image.

Later layers are ImageNet-specific (detecting dogs, cars, plants) and won't directly transfer.

**Practical consequence:** A ResNet trained on ImageNet can detect product defects reasonably well with fine-tuning. The early layers already "know" edges and textures, so you only need to retrain the final layers to learn "what does a defective product look like?"

This is why transfer learning works: generic feature detection transfers, task-specific decisions don't.

---

## Task 3: Transfer Learning in Practice (20 minutes)

### Scenario

You have 400 X-ray images (200 normal, 200 showing pneumonia). You want to build a classifier. Your colleague suggests training a CNN from scratch on this data.

You're skeptical. You know:
- 400 images is small for training from scratch
- Pre-trained models exist (trained on millions of medical images)
- Fine-tuning might be better

Analyse the transfer learning strategies below.

### Mini-Exercise 3A: Rank Transfer Learning Strategies

**Question:** Rank these transfer learning approaches from fastest to train to most accurate for your 400-image X-ray dataset. Explain your ranking.

Strategies:
- (A) Train from scratch
- (B) Freeze all pre-trained layers, only train final classifier
- (C) Freeze first half of layers, fine-tune second half + classifier

**Sample Answer:**

**Fastest → Slowest:**
1. **(B) Fastest** — Freeze everything, train only final classifier. Only the new output layer weights update. Maybe 1000 parameters total.
2. **(C) Medium** — Freeze first half, update second half. Backprop through multiple layers. Maybe 100k parameters update.
3. **(A) Slowest** — Train from scratch. All millions of parameters update. Requires many epochs to converge.

**Most Accurate → Least Accurate (for 400 images):**
1. **(C) Most accurate** — You're fine-tuning the deeper layers to specialise for X-rays while keeping generic edge detection frozen. Best trade-off.
2. **(B) Second** — Works well if the pre-trained model already learned X-ray-like patterns (unlikely; most pre-trained models see natural images).
3. **(A) Least accurate** — Training from scratch on 400 images causes severe overfitting. The model memorises the 400 images instead of learning.

**Recommendation:** Strategy (C). The first half of the network (trained on millions of images) already detects edges and basic structures well. Fine-tuning the deeper layers lets the model adapt to X-ray-specific patterns without overfitting.

### Mini-Exercise 3B: Transfer Learning Gains

**Question:** A pre-trained model achieves 91% accuracy on your X-ray task after fine-tuning. Training from scratch achieves 71% with 400 images. What does this tell you about the value of pre-trained features for medical imaging?

**Sample Answer:**

**The 20% accuracy gap (91% - 71%) is huge.** It demonstrates:

1. **Pre-trained features are valuable:** Even though pre-trained models were trained on natural images (cats, cars, etc.), the early layers learned edge and texture detection that transfers directly to X-rays. The model doesn't start from scratch; it starts already knowing "how to detect boundaries."

2. **Small datasets benefit most from transfer learning:** With 400 images, training from scratch can't learn robust patterns — it overfits. Fine-tuning doesn't overfit because the early layers are frozen and generalisable.

3. **Domain matters less than we think for early features:** Edges are edges, whether in nature or medical images. The model learned "edges" on millions of natural images and applies that knowledge to X-rays.

**Real-world implication:** You should always use transfer learning for medical imaging unless you have 100k+ labelled images. The 20% gain is too valuable to ignore.

### Reflection: Risks of Domain Mismatch

**Question:** What are the risks of using a model pre-trained on natural images (ImageNet) for medical imaging? How does fine-tuning help?

**Sample Answer:**

**Risks:**

1. **Different visual properties:** Natural images are RGB colour; X-rays are grayscale. Natural images have complex backgrounds; medical images are structured. The pre-trained model's early layer filters might be optimised for colour gradients, not grayscale contrast.

2. **Statistical mismatch:** ImageNet has balanced lighting, variety of objects. X-rays have consistent lighting but much less object diversity. The model's normalisation statistics (mean and std) might not match X-ray data.

3. **Task mismatch:** ImageNet distinguishes 1000 different objects. Medical imaging distinguishes "disease present" vs "disease absent" — a fundamentally different task.

**How fine-tuning helps:**

- **Gradual adaptation:** Freezing early layers (generic features) and fine-tuning deep layers (task-specific) is a compromise. You keep proven edge detection but adapt higher-level patterns to X-rays.

- **Regularisation:** Fine-tuning on a small dataset (400 images) is stable because frozen early layers prevent overfitting. The model can't memorise — too much is locked.

- **Efficiency:** You don't need to relearn edge detection from scratch. The model specialises on what's different (medical image patterns) and reuses what's the same (edges, shapes).

**Best practice:** For medical imaging with limited data, fine-tune the last 2-3 layers only. This balances adaptation (to medical images) with stability (frozen early layers prevent overfitting).

---

## Learning App Idea 🔨

**Bring to next session:** One learning app idea about computer vision.

Think about what was most confusing or interesting:
- How filters work? Build a **Filter Visualiser** showing conv layers detecting edges → textures → shapes
- How pooling reduces data? Build a **Pooling Explorer** showing max pooling in action
- How transfer learning speeds up training? Build a **Transfer Learning Simulator** comparing from-scratch vs. fine-tuned accuracy
- How data augmentation helps? Build an **Augmentation Viewer** showing flips, rotations, crops

Template:

**App Title:** [e.g., "Convolution Filter Explorer"]

**Problem:** [e.g., "Students don't understand what convolution filters do; they seem magical."]

**Your solution:** [e.g., "Upload an image. Visualise each filter's output (edges, textures). Let users drag a filter across the image manually to see what it's detecting."]

**Why it matters:** [e.g., "Seeing conv layers as simple pattern detectors (not magic) demystifies CNNs."]

Bring a sketch to the next session!

---

## Bring to Next Session

- Completed answers to all three mini-exercises and reflections
- One learning app idea (sketch or description)
- Any confusion about convolutions, pooling, or transfer learning — we'll clarify!
