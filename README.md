# DigitSense

Production-ready MLP for MNIST handwritten digit classification.
Built with PyTorch and PyTorch Lightning. Every hyperparameter is config-driven.

**Target accuracy:** ~98.5% | **Architecture:** 784 → 512 → 256 → 128 → 10

---

## Quick start (Google Colab)

```python
# Step 1 — Install dependencies
!pip install torch pytorch-lightning torchmetrics pandas scikit-learn matplotlib seaborn pyyaml kaggle

# Step 2 — Upload your kaggle.json API key, then download data
from google.colab import files
files.upload()  # upload kaggle.json
!mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
!kaggle competitions download -c digit-recognizer
!unzip digit-recognizer.zip -d data/raw/

# Step 3 — Clone or upload this project, then train
!python train.py
```

---

## Project structure

```
digitsense/
├── config.yaml                  # single source of truth for all hyperparameters
├── train.py                     # main training entry point
├── requirements.txt
├── README.md
├── IMPROVEMENTS.md              # roadmap with paper citations
│
├── data/
│   └── dataset.py               # DataCleaner + MNISTDataset + MNISTDataModule
│
├── models/
│   └── mlp.py                   # configurable MLP architecture
│
├── training/
│   ├── module.py                # Lightning module (loss, optimizer, scheduler, metrics)
│   └── callbacks.py             # early stopping, checkpointing, LR monitor
│
├── evaluation/
│   └── evaluate.py              # confusion matrix, per-class F1, misclassification gallery
│
├── experiments/
│   └── run_sweep.py             # 6-experiment hyperparameter comparison sweep
│
├── checkpoints/                 # saved model checkpoints (auto-created)
├── logs/                        # training logs / CSV metrics (auto-created)
└── outputs/                     # evaluation plots (auto-created)
```

---

## Configuration

All hyperparameters live in `config.yaml`. Change any value and re-run — no code changes needed.

```yaml
model:
  hidden_layers: [512, 256, 128]  # change architecture here
  activation: "gelu"              # relu | leaky_relu | gelu | elu | mish | silu
  dropout_rate: 0.3
  use_batch_norm: true

training:
  optimizer: "adamw"              # adam | adamw | sgd | rmsprop
  learning_rate: 0.001
  scheduler: "cosine"             # cosine | plateau | onecycle | step
  batch_size: 128
  loss_function: "cross_entropy"  # cross_entropy | nll | focal
  label_smoothing: 0.1
```

---

## Training

```bash
# Default config
python train.py

# Custom config
python train.py --config my_config.yaml
```

Training automatically:
- Runs a data quality audit (duplicates, constant images, class balance, pixel range)
- Splits data 60% train / 20% val / 20% test with stratification
- Logs loss, accuracy, F1 every epoch
- Saves the best checkpoint by val accuracy
- Early stops if val loss does not improve for 10 epochs
- Runs final test evaluation on the locked test set

---

## Evaluation

```bash
python evaluation/evaluate.py --checkpoint checkpoints/best-epoch=XX-val_accuracy=0.XXXX.ckpt
```

Produces in `outputs/`:
- `confusion_matrix.png` — normalized 10×10 confusion matrix
- `misclassifications.png` — gallery of images the model got wrong
- `learning_curves.png` — train/val loss and accuracy over epochs

---

## Hyperparameter sweep

```bash
python experiments/run_sweep.py
```

Runs 6 systematic experiments comparing:
- SGD vs Adam vs AdamW
- ReLU vs GELU vs LeakyReLU vs Mish
- Batch sizes: 64, 128, 256
- Dropout: 0.2, 0.3, 0.5

Results saved to `outputs/experiment_results.csv`.

---

## Architecture

```
Input (784)
    │
    ▼
Linear(784 → 512) → BatchNorm → GELU → Dropout(0.3)
    │
    ▼
Linear(512 → 256) → BatchNorm → GELU → Dropout(0.3)
    │
    ▼
Linear(256 → 128) → BatchNorm → GELU → Dropout(0.3)
    │
    ▼
Linear(128 → 10)
    │
    ▼
Output (10 logits — one per digit)
```

**Total parameters:** ~567,000

---

## Design decisions

| Decision | Choice | Why |
|---|---|---|
| Activation | GELU | Smooth, probabilistic, used in BERT/GPT, best empirical performance |
| Optimizer | AdamW | Adam with decoupled weight decay — modern standard |
| Scheduler | Cosine annealing | Smooth decay, no manual step tuning, pairs well with AdamW |
| Regularization | BatchNorm + Dropout | BatchNorm stabilizes training, Dropout prevents co-adaptation |
| Loss | CrossEntropy + label smoothing 0.1 | Smoothing penalizes overconfident predictions, improves calibration |
| Weight init | He (Kaiming) | Designed for ReLU-family activations, prevents vanishing gradients |
| Split | Stratified 60/20/20 | Equal class representation in every split |

---

## Review question answers

See `IMPROVEMENTS.md` for detailed answers to all review questions including:
- Why activation functions are necessary
- How SGD and Adam differ
- Purpose of dropout and weight decay
- Vanishing/exploding gradient solutions
- Loss function comparison
- Transfer learning (feature extraction vs fine-tuning)
- Handling imbalanced classification

---

## License

MIT
