import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import time


K = 50                 
C = 1.0               
sigma = 0.0
filename = '/kaggle/working/cifar_baseline.pth' 
communication_rounds = 3000

# ==========================================
# SETUP & ARCHITECTURE (ACGAN)
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Starting Phase 2. Target output: {filename}")
print(f"Using device: {device}")

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
train_dataset = datasets.CIFAR10(root='/kaggle/working/data', train=True, download=True, transform=transform)

num_agents = 5
num_classes = 10
labels = np.array(train_dataset.targets)
agent_datasets = []
for i in range(num_agents):
    class1, class2 = (i * 2) % 10, (i * 2 + 1) % 10
    indices = np.where((labels == class1) | (labels == class2))[0]
    agent_datasets.append(Subset(train_dataset, indices))

agent_loaders = [DataLoader(ds, batch_size=64, shuffle=True, num_workers=2, pin_memory=True) for ds in agent_datasets]

class Generator(nn.Module):
    def __init__(self, latent_dim=100, num_classes=10):
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, latent_dim)
        self.init_size = 8 
        self.l1 = nn.Sequential(nn.Linear(latent_dim, 256 * self.init_size ** 2))
        self.conv_blocks = nn.Sequential(
            nn.BatchNorm2d(256), nn.Upsample(scale_factor=2),
            nn.Conv2d(256, 128, 3, 1, 1), nn.BatchNorm2d(128, 0.8), nn.LeakyReLU(0.2, inplace=True),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(128, 64, 3, 1, 1), nn.BatchNorm2d(64, 0.8), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 3, 3, 1, 1), nn.Tanh()
        )
    def forward(self, noise, labels):
        gen_input = torch.mul(self.label_emb(labels), noise)
        out = self.l1(gen_input)
        return self.conv_blocks(out.view(out.shape[0], 256, self.init_size, self.init_size))

class Discriminator(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        def block(in_filters, out_filters, bn=True):
            b = [nn.Conv2d(in_filters, out_filters, 3, 2, 1), nn.LeakyReLU(0.2, inplace=True), nn.Dropout2d(0.25)]
            if bn: b.append(nn.BatchNorm2d(out_filters, 0.8))
            return b

        self.model = nn.Sequential(*block(3, 16, bn=False), *block(16, 32), *block(32, 64), *block(64, 128))
        ds_size = 2 
        self.adv_layer = nn.Sequential(nn.Linear(128 * ds_size ** 2, 1), nn.Sigmoid()) 
        self.aux_layer = nn.Sequential(nn.Linear(128 * ds_size ** 2, num_classes))     

    def forward(self, img):
        out = self.model(img)
        out = out.view(out.shape[0], -1)
        return self.adv_layer(out), self.aux_layer(out)

latent_dim = 100
agents_G = [Generator(latent_dim, num_classes).to(device) for _ in range(num_agents)]
agents_D = [Discriminator(num_classes).to(device) for _ in range(num_agents)]
optim_G = [optim.Adam(g.parameters(), lr=0.0002, betas=(0.5, 0.999)) for g in agents_G]
optim_D = [optim.Adam(d.parameters(), lr=0.0002, betas=(0.5, 0.999)) for d in agents_D]

adversarial_loss = nn.BCELoss().to(device)
auxiliary_loss = nn.CrossEntropyLoss().to(device)

# ==========================================
# TRAINING LOOP
# ==========================================
start_time = time.time()
for round_num in range(communication_rounds):
    for agent_id in range(num_agents):
        loader, G, D, opt_G, opt_D = agent_loaders[agent_id], agents_G[agent_id], agents_D[agent_id], optim_G[agent_id], optim_D[agent_id]
        data_iter = iter(loader)
        
        for step in range(K):
            try: real_imgs, real_labels = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                real_imgs, real_labels = next(data_iter)
                
            real_imgs, real_labels = real_imgs.to(device), real_labels.to(device)
            batch_size_actual = real_imgs.size(0)
            valid = torch.ones(batch_size_actual, 1, device=device)
            fake = torch.zeros(batch_size_actual, 1, device=device)
            
            # --- Train D ---
            opt_D.zero_grad()
            real_pred, real_aux = D(real_imgs)
            z = torch.randn(batch_size_actual, latent_dim, device=device)
            gen_labels = torch.randint(0, num_classes, (batch_size_actual,), device=device)
            fake_imgs = G(z, gen_labels).detach()
            fake_pred, fake_aux = D(fake_imgs)
            
            d_loss = (adversarial_loss(real_pred, valid) + auxiliary_loss(real_aux, real_labels) + 
                      adversarial_loss(fake_pred, fake) + auxiliary_loss(fake_aux, gen_labels)) / 4
            d_loss.backward()
            opt_D.step()
            
            # --- Train G ---
            opt_G.zero_grad()
            z = torch.randn(batch_size_actual, latent_dim, device=device)
            fake_imgs = G(z, gen_labels)
            validity, pred_label = D(fake_imgs)
            
            g_loss = 0.5 * (adversarial_loss(validity, valid) + auxiliary_loss(pred_label, gen_labels))
            g_loss.backward()
            opt_G.step()

    # ==========================================
    # TRUSTED AGGREGATOR (DP SYNCHRONIZATION)
    # ==========================================
    with torch.no_grad():
        avg_G_state = {}
        avg_D_state = {}
        
        # PROACTIVE FIX: Safe float casting for batch norm layers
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

        for g in agents_G: g.load_state_dict(avg_G_state)
        for d in agents_D: d.load_state_dict(avg_D_state)

    if (round_num + 1) % 100 == 0:
        print(f"Round {round_num + 1}/{communication_rounds} | Time: {(time.time() - start_time) / 60:.1f} min")

torch.save(agents_G[0].state_dict(), filename)
print(f"Success! Saved to {filename}. Please download it from the right-hand panel.")