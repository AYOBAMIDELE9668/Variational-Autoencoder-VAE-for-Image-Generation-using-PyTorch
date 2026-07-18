# Variational-Autoencoder-VAE-for-Image-Generation-using-PyTorch
A deep learning project that implements a Convolutional Variational Autoencoder (VAE) using PyTorch to learn a probabilistic latent representation of handwritten digit images and generate new images by sampling from the learned latent space.

# Overview

Variational Autoencoders (VAEs) are one of the foundational generative models in deep learning. Unlike a traditional autoencoder, which learns a deterministic latent representation for image reconstruction, a VAE learns a probability distribution over the latent space.

This enables the model to generate entirely new images by sampling random latent vectors from a Gaussian distribution and decoding them into realistic images.

This project demonstrates the complete VAE pipeline, including encoding, latent space learning, reparameterization, decoding, reconstruction, and image generation.

---

# Project Objectives

The objectives of this project were to:

- Build a Convolutional Variational Autoencoder (VAE) from scratch using PyTorch.
- Learn a probabilistic latent representation of handwritten digit images.
- Implement the reparameterization trick for differentiable sampling.
- Train the model using the Evidence Lower Bound (ELBO) objective.
- Generate new handwritten digits by sampling random latent vectors.
- Visualize reconstructed and generated images.
- Understand one of the core architectures behind modern generative AI systems.

---

# Dataset

## MNIST Handwritten Digit Dataset

The project uses the MNIST handwritten digit dataset provided by TorchVision.

### Dataset Information

| Property | Value |
|----------|------:|
| Training Images | 60,000 |
| Test Images | 10,000 |
| Classes | 10 |
| Image Size | 28 × 28 |
| Channels | 1 (Grayscale) |
| Pixel Range | 0 to 1 |
| Source | TorchVision |

The dataset is automatically downloaded during training.

---

# Data Preprocessing

The following preprocessing steps were applied:

- Converted images into PyTorch tensors.
- Normalized pixel values to the range `[0, 1]`.
- Loaded images using PyTorch DataLoader.
- Shuffled the training dataset during each epoch.

---

# Model Architecture

The model consists of three major components.

## Encoder

The encoder extracts image features and predicts the parameters of the latent distribution.

```text
Input Image (28 × 28)

↓

Conv2D

↓

Batch Normalization

↓

ReLU

↓

Conv2D

↓

Batch Normalization

↓

Flatten

↓

Mean (μ)

Log Variance (logσ²)
```

---

## Reparameterization Trick

Instead of directly sampling from the learned distribution, the model applies the reparameterization trick.

```text
z = μ + σ × ε

where

ε ~ N(0,1)
```

This operation enables gradients to flow through the sampling process during backpropagation.

---

## Decoder

The decoder reconstructs or generates images from latent vectors.

```text
Latent Vector

↓

Fully Connected Layer

↓

ConvTranspose2D

↓

Batch Normalization

↓

ReLU

↓

ConvTranspose2D

↓

Sigmoid

↓

Generated Image (28 × 28)
```

---

# Loss Function

The model was trained using the Evidence Lower Bound (ELBO).

The ELBO consists of two components.

## Reconstruction Loss

Measures how accurately the reconstructed image matches the original input image.

Binary Cross Entropy (BCE) was used.

```text
Reconstruction Loss = BCE(Reconstructed Image, Original Image)
```

---

## KL Divergence

Regularizes the latent distribution by forcing it to resemble a standard Gaussian distribution.

```text
KL Divergence

=

−0.5 × Σ(1 + logσ² − μ² − exp(logσ²))
```

---

## Total Loss

```text
ELBO Loss

=

Reconstruction Loss

+

KL Divergence
```

---

# Technologies Used

- Python
- PyTorch
- TorchVision
- NumPy
- Matplotlib
- tqdm

---

# Training Configuration

| Parameter | Value |
|-----------|------:|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 128 |
| Epochs | 20 |
| Loss Function | ELBO |
| Reconstruction Loss | Binary Cross Entropy |
| Latent Dimension | 20 |
| Device | CPU / GPU (CUDA Supported) |

---

# Training Pipeline

The training workflow follows these steps.

```text
Input Image

↓

Encoder

↓

Mean (μ)

↓

Log Variance (logσ²)

↓

Reparameterization Trick

↓

Latent Vector

↓

Decoder

↓

Reconstructed Image

↓

ELBO Loss

↓

Backpropagation

↓

Parameter Update
```

---

# What I Implemented

The project includes the following features.

- Convolutional Variational Autoencoder
- Convolutional encoder
- Convolutional decoder
- Reparameterization trick
- ELBO loss
- KL Divergence computation
- Binary Cross Entropy reconstruction loss
- Random latent sampling
- Image generation
- Image reconstruction
- GPU support
- Automatic dataset download
- Model checkpoint saving
- Learning rate scheduling
- Visualization of generated images
- Latent space sampling
- Modular project structure

---

# Model Output

After training, the model produces two types of outputs.

## Image Reconstruction

The model reconstructs an input image after encoding it into the latent space.

```text
Original Image

↓

Encoder

↓

Latent Representation

↓

Decoder

↓

Reconstructed Image
```

---

## Image Generation

The model generates completely new handwritten digits by sampling random latent vectors.

```text
Random Noise

↓

Latent Vector

↓

Decoder

↓

Generated Digit
```

These generated digits were not present in the training dataset.

---

# Performance Summary

The Variational Autoencoder successfully learned a continuous latent representation of handwritten digits.

The trained model was able to:

- Reconstruct handwritten digit images.
- Generate realistic new handwritten digits.
- Produce smooth latent space representations.
- Sample random vectors to create unseen images.

The convergence of the ELBO loss throughout training indicated stable optimization and successful learning.

---

# Latent Space Learning

One of the key advantages of a Variational Autoencoder is learning a smooth latent space.

Nearby latent vectors generate visually similar images.

This allows smooth interpolation between two different handwritten digits.

Example.

```text
Digit 2

↓

Latent Space

↓

Digit 3
```

Instead of abruptly changing between digits, intermediate latent vectors generate gradual transitions.

---

# Applications

Variational Autoencoders are widely used in:

- Image generation
- Image reconstruction
- Representation learning
- Image compression
- Anomaly detection
- Medical imaging
- Face generation
- Data augmentation
- Feature extraction
- Missing data imputation
- Latent space interpolation
- Semi-supervised learning

---

# Relationship to Modern Generative AI

Variational Autoencoders introduced the concept of probabilistic latent variable modeling.

Many modern generative AI systems build upon concepts introduced by VAEs.

These include:

- Latent Diffusion Models
- Stable Diffusion
- Representation learning
- Probabilistic generative modeling
- Latent space manipulation

Although diffusion models have largely surpassed VAEs in image quality, VAEs remain an important building block in modern image generation pipelines.

---

# Skills Demonstrated

This project demonstrates practical experience in:

- Deep Learning
- PyTorch
- Variational Autoencoders
- Generative AI
- Computer Vision
- Probabilistic Modeling
- Latent Space Learning
- CNN Encoder-Decoder Architectures
- ELBO Optimization
- KL Divergence
- Image Generation
- Model Training
- GPU Computing
- Model Checkpointing

---

# Repository Structure

```text
VAE-MNIST/
│
├── config.py
├── dataset.py
├── model.py
├── train.py
├── generate.py
├── latent_space.py
├── utils.py
├── requirements.txt
├── README.md
│
├── checkpoints/
│   ├── best_vae.pth
│   └── last_vae.pth
│
└── samples/
    ├── generated_images.png
    ├── reconstruction.png
    └── latent_interpolation.png
```

---

# Installation

Clone the repository.

```bash
git clone https://github.com/yourusername/VAE-MNIST.git
```

Install dependencies.

```bash
pip install -r requirements.txt
```

---

# Usage

Train the model.

```bash
python train.py
```

Generate new handwritten digits.

```bash
python generate.py
```

Visualize the latent space.

```bash
python latent_space.py
```

---

# Future Improvements

Possible extensions include:

- Conditional Variational Autoencoder (CVAE)
- Beta-VAE
- Vector Quantized VAE (VQ-VAE)
- Hierarchical VAE
- Convolutional Residual Blocks
- Attention Mechanisms
- Higher Resolution Image Generation
- CelebA Dataset
- CIFAR-10 Dataset
- Latent Diffusion Integration

---

# Project Outcome

This project successfully implemented a Convolutional Variational Autoencoder capable of learning a structured probabilistic latent representation of handwritten digit images.

The model was trained using the ELBO objective, combining reconstruction loss and KL divergence to balance accurate image reconstruction with meaningful latent space regularization.

After training, the model was able to reconstruct input images, sample from the learned latent distribution, and generate entirely new handwritten digits. This project establishes a strong foundation for advanced generative models such as Conditional VAEs, GANs, Diffusion Models, and Stable Diffusion, making it a key milestone in learning modern image generation techniques.
