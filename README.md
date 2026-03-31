# Enhancing Privacy in FedGAN via Differentially Private Weight Aggregation

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)

**Author:** Shaswata Das  
**Institution:** East Delta University  

## 📑 Abstract
This repository contains the official implementation for the thesis *"Enhancing Privacy in FedGAN via Differentially Private Weight Aggregation"*. 

Federated Generative Adversarial Networks (FedGANs) allow multiple clients to collaboratively train a global GAN without sharing raw local data. However, standard Federated Learning is still vulnerable to inference attacks. This project implements a **Differentially Private (DP) Trusted Aggregator** that injects mathematically calibrated Gaussian noise ($\sigma$) into the model weights during the synchronization interval ($K$). 

We evaluate this architecture on both **MNIST** (using a standard CNN) and **CIFAR-10** (using an ACGAN), successfully proving the **Privacy-Utility Trade-off** using Fréchet Inception Distance (FID) scores.

---

## 📊 Quantitative Results (The Privacy-Utility Trade-off)

The primary finding of this thesis is that the architecture successfully absorbs Differential Privacy noise, protecting local agent data while avoiding catastrophic mode collapse. The mathematical cost of privacy is reflected in the FID scores below (Lower FID = Better Image Quality).

| Dataset | Synchronization Interval ($K$) | Privacy Noise ($\sigma$) | FID Score (Utility) |
| :--- | :--- | :--- | :--- |
| **MNIST** | 50 | 0.0 (Baseline) | **28.77** |
| **MNIST** | 50 | 0.01 (Private) | **67.03** |
| | | | |
| **CIFAR-10** | 50 | 0.0 (Baseline) | **225.67** |
| **CIFAR-10** | 100 | 0.01 (Private) | **269.50** |

*(Note: CIFAR-10 Private utilizes $K=100$, demonstrating network resilience under reduced communication overhead).*

---

## 📁 Repository Structure

Because the Generator networks are highly optimized, the pre-trained weights (`.pth` files) are lightweight (<10MB) and included directly in this repository for instant evaluation.

```
 ┣ 📂 models/                      # Pre-trained Generator Weights
 ┃ ┣ 📜 cifar_baseline.pth
 ┃ ┣ 📜 cifar_private.pth
 ┃ ┣ 📜 mnist_baseline.pth
 ┃ ┗ 📜 mnist_private.pth
 ┣ 📂 scripts/                     # Source Code
 ┃ ┣ 📜 evaluation.py              # FID calculation script
 ┃ ┣ 📜 generate_cifar10.py        # Generates 10k CIFAR images
 ┃ ┣ 📜 generate_mnist.py          # Generates 10k MNIST images
 ┃ ┣ 📜 train_cifar10_baseline.py  
 ┃ ┣ 📜 train_cifar10_private.py   
 ┃ ┣ 📜 train_mnist_baseline.py    
 ┃ ┗ 📜 train_mnist_private.py     
 ┣ 📜 .gitignore
 ┣ 📜 README.md
 ┗ 📜 requirements.txt

```
## 🚀 How to Run on Kaggle

To leverage Kaggle's free GPU accelerators, do not run these scripts from the command line. Instead, use the following notebook workflow:

### 1. Setting Up Your Notebook

1. Create a new notebook on [Kaggle](https://www.kaggle.com/).
    
2. In the right-hand panel, go to **Session Options > Accelerator** and select a GPU (e.g., **GPU T4 x2** or **P100**).
    
3. Open the `scripts/` folder in this repository. **Copy the raw code from the individual `.py` scripts you wish to run and paste them into separate, individual cells within your Kaggle notebook.**
    

### 2. Accessing Pre-Trained Models (No Retraining Required)

The pre-trained Generator weights (`.pth` files) are hosted publicly on the **Kaggle Models** hub. You can use these to generate images and calculate FID scores immediately without waiting hours for training.

**How to attach the models to your notebook:**

1. In your Kaggle notebook, click on **+ Add Models** in the right-hand panel.
    
2. Search for `Differentially Private FedGANs` or use the direct link:
    
    👉 `https://www.kaggle.com/models/shaswata28/differentially-private-fedgans`
    
3. Click the **+** icon to attach it to your session.
    
4. The models are now mounted in your environment! _Note: Make sure the file paths in your generator/evaluation script cells point to the correct Kaggle model directory (e.g., `/kaggle/input/differentially-private-fedgans/PyTorch/...`)._
    

## How to Generate Images & Calculate FID

1. **Run the Image Factories:** After loading the models, run the notebook cell containing the code from `generate_mnist.py` or `generate_cifar10.py`. These scripts will load the `.pth` files from `/kaggle/input/...`, download the real datasets for comparison, and generate 10,000 baseline and 10,000 private fake images into your `/kaggle/working/` directory.
    
2. **Calculate the FID Scores:**
    
    Once the images are generated, run the cell containing the code from `evaluation.py`. This utilizes the official `pytorch-fid` library to calculate the mathematical distance between the real and generated image distributions.
    

## How to train models from scratch

🧠 **Training Methodology**

If you wish to reproduce the 250,000+ local training steps from scratch, you can run the training script cells directly.

**Hyperparameters:**

- **Agents:** 5 (Strictly Non-IID Partitioning)
    
- **Clipping Bound ($C$):** 1.0
    
- **Communication Rounds:** 1000 (MNIST) / 3000 (CIFAR-10)
    

**To run a training phase:**

Simply execute the notebook cell containing the code for the desired training script (e.g., the code from `train_cifar10_private.py`).

_Note: Training the CIFAR-10 models takes approximately 5.5 hours per run on an NVIDIA T4 GPU. Ensure your Kaggle session does not time out by keeping the tab active or committing the notebook._

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome! Feel free to check the issues page.

## License

[MIT](LICENSE) © 2026 Shaswata Das
