# DigitSense — improvement roadmap

## Current performance ceiling

An MLP on MNIST achieves approximately 98–98.5% accuracy with the configuration in this project. This is strong, but not the state of the art. Understanding *why* requires understanding the fundamental limitation of MLPs for image data.

---

## Why MLPs are not the best tool for images

### The core problem: spatial blindness

An MLP flattens the 28×28 image into a single vector of 784 numbers before processing it. This destroys all spatial relationships. The network has no idea that pixel at position (3, 4) is a neighbour of pixel at position (3, 5). It treats every pixel as equally related to every other pixel.

This means:
- A digit "3" shifted two pixels to the right looks completely different to the MLP
- A slightly rotated digit is treated as an entirely new image
- The network must memorize every variation of every digit separately

### What CNNs do differently

Convolutional Neural Networks, introduced in LeCun et al. (1998) — *"Gradient-Based Learning Applied to Document Recognition"* — solve this with two ideas:

**Local connectivity:** Each filter looks at a small patch (e.g. 3×3 pixels) at a time, learning local features like edges, curves, and corners that appear everywhere in the image.

**Weight sharing:** The same filter is applied at every position in the image. This means the network learns "edge detector" once, not separately for every location where an edge might appear. This reduces parameters dramatically and forces generalization.

**Translational invariance:** Pooling layers make the network robust to small shifts in position. A "3" shifted by 2 pixels is still recognized as a "3".

---

## Improvement path — ordered by expected impact

### 1. Switch to a CNN — +0.8 to 1.5% accuracy

Replace the MLP with a simple CNN:

```
Conv2d(1, 32, 3) → BatchNorm → ReLU → MaxPool
Conv2d(32, 64, 3) → BatchNorm → ReLU → MaxPool
Flatten → Linear(1600, 128) → ReLU → Dropout → Linear(128, 10)
```

Expected accuracy: ~99.3%. Reference: LeNet-5 (LeCun, 1998).

### 2. Data augmentation — +0.2 to 0.5%

MNIST digits in the real world vary in rotation, scale, and position. Adding random augmentations during training forces the model to generalize:

```python
transforms.Compose([
    transforms.RandomRotation(degrees=10),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
])
```

### 3. Transfer learning with fine-tuning — contextual improvement

For a related but harder task (e.g. handwritten letters, or digits from a different script), transfer learning would be the right approach:

- **Feature extraction:** Freeze the CNN backbone trained on MNIST, replace the classification head, train only the head on the new dataset. Fast, requires very little new data.
- **Fine-tuning:** Unfreeze the full network and train end-to-end at a very low learning rate. Achieves better accuracy when the new dataset is large enough.

Reference: Pan & Yang (2010) — *"A Survey on Transfer Learning"*.

### 4. Residual connections — deeper without degradation

For networks deeper than ~5 layers, plain MLPs and CNNs suffer from vanishing gradients — the gradient signal weakens as it flows back through layers and early layers stop learning. ResNet (He et al., 2015) solves this with skip connections:

```
output = F(x) + x
```

Adding the input directly to the output of a block means gradients can flow directly backwards, bypassing the transformation. This allows training of networks with 50, 100, or even 1000 layers.

Reference: He et al. (2015) — *"Deep Residual Learning for Image Recognition"*.

### 5. Vision Transformer (ViT) — the modern frontier

Dosovitskiy et al. (2020) — *"An Image is Worth 16x16 Words"* — showed that transformers, originally designed for text, can match or beat CNNs on image tasks when trained at scale.

The image is split into 16×16 patches, each treated as a "token" like a word in a sentence. Self-attention then allows every patch to attend to every other patch globally.

For MNIST specifically this is overkill, but understanding the direction matters: the field is moving towards unified architectures that handle images, text, and other modalities with the same model.

Reference: Dosovitskiy et al. (2020) — *"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"*.

---

## Handling class imbalance (for real-world extensions)

MNIST is perfectly balanced (approximately equal samples per digit). But in real-world digit recognition — handwritten forms, medical records, bank cheques — some digits appear far more often than others.

Strategies:

1. **Class-weighted loss:** Pass `weight` parameter to `CrossEntropyLoss`, giving higher weight to rare classes.
2. **Oversampling:** Use `WeightedRandomSampler` in PyTorch to oversample minority classes in each batch.
3. **Focal loss:** Down-weight easy (frequently correct) examples, focus learning on hard examples. Already implemented in `training/module.py`.
4. **Synthetic data generation:** Use SMOTE or GAN-based augmentation to generate new examples of rare classes.

---

## Deployment path

Once accuracy is satisfactory, the model can be deployed as:

1. **REST API:** Wrap inference in a FastAPI endpoint. Accept base64 image, return predicted digit + confidence.
2. **Mobile:** Export to ONNX or TorchScript, run on-device with no internet required.
3. **Edge device:** Quantize to INT8 (reduces model size 4×, speeds up inference 2–4×) using `torch.quantization`.

---

## Summary table

| Improvement | Expected accuracy | Difficulty | Reference |
|---|---|---|---|
| Current MLP | ~98.5% | — | This project |
| Simple CNN | ~99.3% | Low | LeCun et al., 1998 |
| CNN + augmentation | ~99.5% | Low | — |
| ResNet-style CNN | ~99.6% | Medium | He et al., 2015 |
| Transfer learning | task-dependent | Medium | Pan & Yang, 2010 |
| Vision Transformer | ~99.7% | High | Dosovitskiy et al., 2020 |

---

## References

- LeCun, Y., et al. (1998). Gradient-Based Learning Applied to Document Recognition. *Proceedings of the IEEE*.
- He, K., et al. (2015). Deep Residual Learning for Image Recognition. *CVPR 2016*.
- Dosovitskiy, A., et al. (2020). An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. *ICLR 2021*.
- Pan, S. J., & Yang, Q. (2010). A Survey on Transfer Learning. *IEEE TKDE*.
