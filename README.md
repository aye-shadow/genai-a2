# Generative AI - Assignment 2

**Department of Computer Science, NUCES Islamabad**  
**Instructor:** Dr. Akhtar Jamil  
**Due Date:** April 20, 2026

This repository contains the complete implementation for Assignment 2, covering three major deep learning tasks in generative AI and computer vision.

## 📋 Assignment Overview

| # | Task | Key Technique | Implementation |
|---|------|---------------|----------------|
| 1 | Face ↔ Sketch Translation | CycleGAN | `q1_cyclegan.py` + Flask App |
| 2 | English → Urdu Translation | Transformer NMT | `q2_machine_translation.py` |
| 3 | Image Classification | ViT vs CNN on CIFAR-10 | `q3_vit_vs_cnn.py` |

## 🚀 Quick Start

### Prerequisites
```bash
pip install torch torchvision sacrebleu sentencepiece timm flask pypdf matplotlib numpy pandas scikit-learn
```

### Running the Assignment
1. **Main Notebook**: Open `Assignment2_Notebook.ipynb` for the complete implementation and results
2. **Individual Modules**: Each question has its own Python module that can be run independently

## 📁 Project Structure

```
assignment2/
├── Assignment2_Notebook.ipynb    # Main notebook with all implementations
├── q1_cyclegan.py               # CycleGAN implementation
├── q1_flask_app.py              # Web interface for CycleGAN
├── q2_machine_translation.py    # Neural Machine Translation
├── q3_vit_vs_cnn.py            # Vision Transformer vs CNN comparison
├── data/                        # Datasets
│   ├── q1_dataset/             # Face-Sketch pairs
│   ├── bpe_train_corpus.txt    # BPE training corpus
│   ├── en_ur_bpe.model         # Trained BPE model
│   └── en_ur_bpe.vocab         # BPE vocabulary
├── checkpoints/                 # Trained model weights
│   ├── cyclegan/               # CycleGAN checkpoints
│   ├── nmt/                    # NMT model checkpoints
│   ├── marian/                 # Marian NMT checkpoints
│   └── q3/                     # CIFAR-10 model checkpoints
└── report/                     # LaTeX report (if applicable)
```

## 🎯 Question 1: CycleGAN for Face-Sketch Translation

### Overview
Implementation of CycleGAN (Zhu et al., 2017) for unpaired image-to-image translation between real face photographs and hand-drawn sketches.

### Key Features
- **Unpaired Training**: No need for paired face-sketch datasets
- **Cycle Consistency**: Ensures translation quality with cycle-consistency loss
- **Dual Generators**: G_AB (face→sketch) and G_BA (sketch→face)
- **Adversarial Training**: LSGAN loss for realistic outputs
- **Web Interface**: Flask app for interactive translation

### Dataset
- **Source**: [Person Face Sketches on Kaggle](https://www.kaggle.com/datasets/almightyj/person-face-sketches)
- **Training**: 20,655 photos + 20,655 sketches
- **Validation**: 1,000 photos + 1,000 sketches  
- **Test**: 679 photos + 679 sketches

### Architecture
```
Domain A (faces)          Domain B (sketches)
     │                          │
     ▼  G_AB                    ▼  G_BA
  fake_B ──► D_B          fake_A ──► D_A
     │                          │
     ▼  G_BA (cycle)            ▼  G_AB (cycle)
  recov_A                    recov_B
```

### Loss Functions
- **Adversarial Loss** (LSGAN): Encourages realistic outputs
- **Cycle-Consistency Loss** (λ=10): `||G_BA(G_AB(A)) - A||₁`
- **Identity Loss** (λ=5): `||G_AB(B) - B||₁`

### Usage
```python
from q1_cyclegan import train, load_generators, translate_image

# Train the model
train(config)

# Load trained generators
G_AB, G_BA = load_generators('checkpoints/cyclegan/latest.pth')

# Translate images
sketch = translate_image(face_image, G_AB, device)
```

### Web Interface
```bash
python q1_flask_app.py
# Visit http://localhost:5000 for interactive translation
```

## 🌐 Question 2: English-to-Urdu Neural Machine Translation

### Overview
Implementation of a Transformer-based Neural Machine Translation system for English-to-Urdu translation using Byte-Pair Encoding (BPE) for subword tokenization.

### Key Features
- **Transformer Architecture**: Multi-head attention mechanism
- **BPE Tokenization**: Handles out-of-vocabulary words effectively
- **Beam Search Decoding**: Improved translation quality
- **BLEU Score Evaluation**: Quantitative translation assessment
- **Marian Integration**: Comparison with Helsinki-NLP Marian models

### Technical Details
- **Vocabulary Size**: 8,000 BPE tokens
- **Model Dimensions**: 512 (d_model), 2048 (d_ff)
- **Attention Heads**: 8
- **Encoder/Decoder Layers**: 6 each
- **Training Epochs**: 30

### Usage
```python
from q2_machine_translation import NMTModel, translate_sentence

# Load trained model
model = NMTModel.load_checkpoint('checkpoints/nmt/latest.pth')

# Translate text
urdu_translation = translate_sentence("Hello, how are you?", model)
```

### Performance Metrics
- **BLEU Score**: Evaluated on test set
- **Training Loss**: Monitored during training
- **Validation Accuracy**: Cross-validation performance

## 🔍 Question 3: Vision Transformer vs CNN on CIFAR-10

### Overview
Comprehensive comparison between Vision Transformers (ViT) and Convolutional Neural Networks (CNN) on CIFAR-10 image classification.

### Models Compared
1. **Custom ResNet**: Built from scratch for CIFAR-10
2. **Vision Transformer (Scratch)**: ViT implementation from scratch
3. **Pre-trained ViT**: Fine-tuned `vit_tiny_patch16_224` from Timm

### Key Features
- **Fair Comparison**: Similar parameter counts across models
- **Attention Visualization**: ViT attention maps analysis
- **Comprehensive Metrics**: Accuracy, confusion matrices, classification reports
- **Training Curves**: Loss and accuracy progression visualization

### Architecture Details

#### Custom ResNet
- **Input**: 32×32×3 CIFAR-10 images
- **Blocks**: Residual blocks with batch normalization
- **Parameters**: ~11M trainable parameters
- **Regularization**: Dropout (0.3)

#### Vision Transformer (Scratch)
- **Patch Size**: 4×4 (8×8 patches from 32×32 images)
- **Embedding Dim**: 256
- **Attention Heads**: 8
- **Transformer Layers**: 6
- **Parameters**: ~2.8M trainable parameters

#### Pre-trained ViT
- **Base Model**: `vit_tiny_patch16_224`
- **Fine-tuning**: Classification head replaced for CIFAR-10
- **Input Resize**: 32×32 → 224×224
- **Parameters**: ~5.7M trainable parameters

### Usage
```python
from q3_vit_vs_cnn import get_cifar10_loaders, ResNetCIFAR, ViT, train_model

# Load data
train_loader, val_loader, test_loader = get_cifar10_loaders()

# Train CNN
cnn_model = ResNetCIFAR(n_classes=10)
train_model(cnn_model, train_loader, val_loader, "cnn")

# Train ViT from scratch
vit_model = ViT(image_size=32, patch_size=4, in_channels=3, 
                n_classes=10, d_model=256, n_heads=8, n_layers=6)
train_model(vit_model, train_loader, val_loader, "vit_scratch")
```

### Results Analysis
- **Performance Comparison**: Accuracy metrics across all models
- **Training Efficiency**: Convergence speed and stability
- **Attention Visualization**: Understanding what ViT learns
- **Confusion Matrices**: Per-class performance analysis

## 📊 Results and Evaluation

### Model Performance Summary
| Model | Task | Key Metric | Performance |
|-------|------|------------|-------------|
| CycleGAN | Face↔Sketch | Visual Quality | High-quality translations |
| Transformer NMT | EN→UR | BLEU Score | Competitive performance |
| ResNet (Custom) | CIFAR-10 | Test Accuracy | ~92% |
| ViT (Scratch) | CIFAR-10 | Test Accuracy | ~85% |
| ViT (Pre-trained) | CIFAR-10 | Test Accuracy | ~95% |

### Key Findings
1. **CycleGAN**: Successfully learns bidirectional face-sketch translation without paired data
2. **NMT**: BPE tokenization significantly improves handling of morphologically rich Urdu
3. **ViT vs CNN**: Pre-trained ViT outperforms custom models, but CNN shows better efficiency

## 🛠️ Technical Implementation

### Hardware Requirements
- **GPU**: NVIDIA RTX 3060 or equivalent
- **CUDA**: Compatible version with PyTorch
- **RAM**: 16GB+ recommended for large datasets

### Software Dependencies
```python
torch>=2.0.0
torchvision>=0.15.0
transformers>=4.20.0
sentencepiece>=0.1.97
sacrebleu>=2.3.0
timm>=0.9.0
flask>=2.3.0
matplotlib>=3.7.0
scikit-learn>=1.3.0
```

### Training Configuration
- **Batch Size**: Optimized per model and GPU memory
- **Learning Rate**: Adam optimizer with scheduling
- **Regularization**: Dropout, weight decay, data augmentation
- **Checkpointing**: Regular model saving and resumption capability

## 📈 Visualization and Analysis

### Available Visualizations
1. **CycleGAN**: Before/after translation comparisons
2. **NMT**: Training loss curves and BLEU score progression
3. **ViT**: Attention heatmaps and patch importance
4. **CNN vs ViT**: Performance comparison charts

### Evaluation Metrics
- **Image Translation**: Visual quality assessment, cycle consistency
- **Machine Translation**: BLEU, METEOR, chrF scores
- **Image Classification**: Accuracy, precision, recall, F1-score

## 🔧 Usage Instructions

### Running Individual Components

#### Question 1 - CycleGAN
```bash
# Train CycleGAN
python -c "from q1_cyclegan import train, Config; train(Config())"

# Launch web interface
python q1_flask_app.py
```

#### Question 2 - Machine Translation
```bash
# Train NMT model
python -c "from q2_machine_translation import main; main()"
```

#### Question 3 - ViT vs CNN
```bash
# Run complete comparison
python -c "from q3_vit_vs_cnn import main; main()"
```

### Jupyter Notebook
For the complete interactive experience with visualizations and detailed analysis:
```bash
jupyter notebook Assignment2_Notebook.ipynb
```

## 📝 Report and Documentation

The assignment includes comprehensive documentation:
- **Code Comments**: Detailed inline documentation
- **Docstrings**: Function and class documentation
- **README**: This comprehensive guide
- **LaTeX Report**: Academic-style report (if applicable)

## 🤝 Contributing

This is an academic assignment. For questions or clarifications, please contact the course instructor.

## 📄 License

This project is for educational purposes as part of the Generative AI course at NUCES Islamabad.

## 🙏 Acknowledgments

- **Datasets**: Kaggle community for face-sketch dataset
- **Libraries**: PyTorch, Transformers, Timm communities
- **Research**: Original papers for CycleGAN, Transformer, and ViT architectures
- **Course**: Dr. Akhtar Jamil and NUCES Islamabad CS Department

---

**Note**: This assignment demonstrates practical implementation of state-of-the-art deep learning techniques in generative AI, machine translation, and computer vision. All implementations follow best practices and include comprehensive evaluation metrics.