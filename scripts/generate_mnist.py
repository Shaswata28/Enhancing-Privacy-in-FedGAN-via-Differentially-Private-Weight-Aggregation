import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torchvision.utils import save_image
import os
from tqdm import tqdm

# ==========================================
# 1. YOUR EXACT PHASE 1 MNIST GENERATOR 
# ==========================================
class Generator(nn.Module):
    def __init__(self, latent_dim=100):
        super().__init__()
        self.init_size = 7
        self.l1 = nn.Sequential(nn.Linear(latent_dim, 128 * self.init_size ** 2))
        self.conv_blocks = nn.Sequential(
            nn.BatchNorm2d(128), nn.Upsample(scale_factor=2),
            nn.Conv2d(128, 128, 3, 1, 1), nn.BatchNorm2d(128, 0.8), nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128, 64, 3, 1, 1), nn.BatchNorm2d(64, 0.8), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 1, 3, 1, 1), nn.Tanh()
        )
    def forward(self, z):
        out = self.l1(z)
        return self.conv_blocks(out.view(out.shape[0], 128, self.init_size, self.init_size))

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"MNIST Image Factory starting on: {device}")

# Create directories 
os.makedirs('/kaggle/working/mnist_real', exist_ok=True)
os.makedirs('/kaggle/working/mnist_fake_baseline', exist_ok=True)
os.makedirs('/kaggle/working/mnist_fake_private', exist_ok=True)

# ---------------------------------------------------------
# STEP A: Extract 10,000 Real Images 
# ---------------------------------------------------------
if len(os.listdir('/kaggle/working/mnist_real')) < 10000:
    print("\nExtracting 10,000 real MNIST images...")
    dataset = datasets.MNIST(root='/kaggle/working/data', train=False, download=True, transform=transforms.ToTensor())
    for i in tqdm(range(10000)):
        img, _ = dataset[i]
        save_image(img, f'/kaggle/working/mnist_real/real_{i}.png')
else:
    print("\nReal images already exist. Skipping extraction.")

# ---------------------------------------------------------
# STEP B: Generate Fake Images
# ---------------------------------------------------------
def generate_mnist_fakes(model_path, output_dir):
    if not os.path.exists(model_path):
        print(f"\nERROR: Could not find '{model_path}'. Check your Kaggle Input path!")
        return
    
    if len(os.listdir(output_dir)) >= 10000:
        print(f"\nImages already generated in '{output_dir}'.")
        return

    print(f"\nGenerating 10,000 images from '{model_path}'...")
    G = Generator(latent_dim=100).to(device)
    G.load_state_dict(torch.load(model_path, map_location=device))
    G.eval()

    with torch.no_grad():
        images_generated = 0
        batch_size = 250 
        
        with tqdm(total=10000) as pbar:
            while images_generated < 10000:
                z = torch.randn(batch_size, 100, device=device)
                gen_imgs = G(z)
                gen_imgs = (gen_imgs + 1.0) / 2.0  # Denormalize
                
                for i in range(batch_size):
                    if images_generated < 10000:
                        save_image(gen_imgs[i], f'{output_dir}/fake_{images_generated}.png')
                        images_generated += 1
                        pbar.update(1)

# Using the exact path from your screenshot
DATASET_PATH = "/kaggle/input/datasets/username/mnist-thesis-models"

generate_mnist_fakes(f'{DATASET_PATH}/mnist_baseline.pth', '/kaggle/working/mnist_fake_baseline')
generate_mnist_fakes(f'{DATASET_PATH}/mnist_private.pth', '/kaggle/working/mnist_fake_private')
print("\nMNIST FACTORY COMPLETE! Ready for FID math.")