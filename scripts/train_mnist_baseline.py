import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import time

K = 50
C = 1.0      
sigma = 0.0  # Run 1: 0.0 | Run 2: 0.01
filename = '/kaggle/working/mnist_baseline.pth' 
communication_rounds = 1000

# ==========================================
# SETUP & ARCHITECTURE
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
print(f"Starting Phase 1. Target output: {filename}")

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
train_dataset = datasets.MNIST(root='/kaggle/working/data', train=True, download=True, transform=transform)

num_agents = 5
labels = np.array(train_dataset.targets)
agent_datasets = []
for i in range(num_agents):
    class1, class2 = (i * 2) % 10, (i * 2 + 1) % 10
    indices = np.where((labels == class1) | (labels == class2))[0]
    agent_datasets.append(Subset(train_dataset, indices))

agent_loaders = [DataLoader(ds, batch_size=128, shuffle=True, num_workers=0, pin_memory=True) for ds in agent_datasets]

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

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(1, 16, 3, 2, 1), nn.LeakyReLU(0.2, inplace=True), nn.Dropout2d(0.25),
            nn.Conv2d(16, 32, 3, 2, 1), nn.BatchNorm2d(32, 0.8), nn.LeakyReLU(0.2, inplace=True), nn.Dropout2d(0.25),
            nn.Conv2d(32, 64, 3, 2, 1), nn.BatchNorm2d(64, 0.8), nn.LeakyReLU(0.2, inplace=True), nn.Dropout2d(0.25),
        )
        self.adv_layer = nn.Sequential(nn.Linear(64 * 4 * 4, 1))

    def forward(self, img):
        out = self.model(img)
        return self.adv_layer(out.view(out.shape[0], -1))

latent_dim = 100
agents_G = [Generator(latent_dim).to(device) for _ in range(num_agents)]
agents_D = [Discriminator().to(device) for _ in range(num_agents)]
optim_G = [optim.Adam(g.parameters(), lr=0.0001, betas=(0.5, 0.999)) for g in agents_G]
optim_D = [optim.Adam(d.parameters(), lr=0.0001, betas=(0.5, 0.999)) for d in agents_D]
adversarial_loss = nn.BCEWithLogitsLoss().to(device)

# ==========================================
# TRAINING LOOP
# ==========================================
start_time = time.time()
for round_num in range(communication_rounds):
    for agent_id in range(num_agents):
        loader, G, D, opt_G, opt_D = agent_loaders[agent_id], agents_G[agent_id], agents_D[agent_id], optim_G[agent_id], optim_D[agent_id]
        data_iter = iter(loader)
        
        for step in range(K):
            try: real_imgs, _ = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                real_imgs, _ = next(data_iter)

            real_imgs = real_imgs.to(device)
            batch_size_actual = real_imgs.size(0)

            valid = torch.ones(batch_size_actual, 1, device=device)
            fake = torch.zeros(batch_size_actual, 1, device=device)
            z = torch.randn(batch_size_actual, latent_dim, device=device)

            # --- Train D ---
            opt_D.zero_grad()
            fake_imgs = G(z).detach()
            
            real_preds = D(real_imgs)
            fake_preds = D(fake_imgs)
            
            loss_D = (adversarial_loss(real_preds, valid) + adversarial_loss(fake_preds, fake)) / 2
            loss_D.backward()
            opt_D.step()

            # --- Train G ---
            opt_G.zero_grad()
            z = torch.randn(batch_size_actual, latent_dim, device=device)
            fake_imgs = G(z)
            fake_preds_for_G = D(fake_imgs)
            
            loss_G = adversarial_loss(fake_preds_for_G, valid)
            loss_G.backward()
            opt_G.step()

    # ==========================================
    # TRUSTED AGGREGATOR (DP SYNCHRONIZATION)
    # ==========================================
    with torch.no_grad():
        avg_G_state = {}
        avg_D_state = {}
        
        # BUG FIX: Cast to float for the mean calculation, then back to original type
        for k in agents_G[0].state_dict().keys():
            original_type = agents_G[0].state_dict()[k].dtype
            avg_G_state[k] = torch.stack([g.state_dict()[k] for g in agents_G]).float().mean(0).to(original_type)
            if sigma > 0 and ("weight" in k or "bias" in k):
                avg_G_state[k] += torch.normal(0.0, sigma * C, size=avg_G_state[k].shape, device=device)

        for k in agents_D[0].state_dict().keys():
            original_type = agents_D[0].state_dict()[k].dtype
            avg_D_state[k] = torch.stack([d.state_dict()[k] for d in agents_D]).float().mean(0).to(original_type)
            if sigma > 0 and ("weight" in k or "bias" in k):
                avg_D_state[k] += torch.normal(0.0, sigma * C, size=avg_D_state[k].shape, device=device)

        # Broadcast the private weights back to all local agents
        for g in agents_G: g.load_state_dict(avg_G_state)
        for d in agents_D: d.load_state_dict(avg_D_state)

    if (round_num + 1) % 10 == 0:  # <--- Change 100 to 10
        print(f"Round {round_num + 1}/{communication_rounds} | Time: {(time.time() - start_time) / 60:.1f} min")

torch.save(agents_G[0].state_dict(), filename)
print(f"Success! Saved to {filename}. Please download it from the right-hand panel.")