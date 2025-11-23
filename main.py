import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision import utils as vutils
import matplotlib.pyplot as plt
import numpy as np
import shutil


train_on_gpu = torch.cuda.is_available()
if not train_on_gpu:
    print('CUDA is not available. Training on CPU ...')
else:
    print('CUDA is available! Training on GPU ...')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

output_dir = "progression_images"
os.makedirs(output_dir, exist_ok=True)

root_dir = "archive"


transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


dataset = datasets.ImageFolder(root_dir, transform=transforms)

dataloader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=2)


class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.main = nn.Sequential(
            
            nn.Conv2d(3, 16, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(16, 32, 4, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(32, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(256, 512, 4, 2, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(512, 1, 4, 1, 0, bias=False),

        )

    def forward(self, x):
        return self.main(x).view(-1, 1).squeeze(1)

class Generator(nn.Module):
    def __init__(self):
        super(Generator, self).__init__()
        self.main = nn.Sequential(
            
            nn.ConvTranspose2d(100, 512, 4, 1, 0, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(True),

            nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),

            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(True),

            nn.ConvTranspose2d(32, 16, 4, 2, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(True),


            nn.ConvTranspose2d(16, 3, 4, 2, 1, bias=False),
            nn.Tanh()

        )
    def forward(self, x):
        if x.dim() == 2:
            x = x.view(x.size(0), x.size(1), 1, 1)
        return self.main(x)


def calculate_fid(generator, epoch, device, n_images=1000):
    print(f"--- Calculating FID for Epoch {epoch} ---")

    fake_path = "temp_fake_images"
    os.makedirs(fake_path, exist_ok=True)

    generator.eval()
    with torch.no_grad():
        for i in range(0, n_images, 16):
            current_batch_size = min(16, n_images - i)

            z = torch.randn(current_batch_size, 100, 1, 1, device=device)
            gen_imgs = generator(z)


            for j, img in enumerate(gen_imgs):
                vutils.save_image(img, f"{fake_path}/img_{i+j}.png", normalize=True)



    real_path = "archive"

    print("Running Inception Network (this takes time)...")
    stream = os.popen(f'pytorch-fid "{real_path}" "{fake_path}" --device {device}')
    output = stream.read()

    print(output)


    try:
        fid_score = float(output.split(':')[-1].strip())
    except:
        fid_score = -1


    shutil.rmtree(fake_path)

    generator.train()
    return fid_score


generator = Generator()
discriminator = Discriminator()
generator = generator.to(device)
discriminator = discriminator.to(device)

criterion = nn.BCEWithLogitsLoss()


generator_optimizer = optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
generator_scheduler = ReduceLROnPlateau(generator_optimizer, "min")
discriminator_optimizer = optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))
discriminator_scheduler = ReduceLROnPlateau(discriminator_optimizer, "min")

epochs = 1000
batch_size = 16

G_losses = []
D_losses = []
fid_scores = []

fixed_noise = torch.randn(16, 100, 1, 1, device=device)




for epoch in range(epochs):
    for i, data in enumerate(dataloader, 0):

        discriminator.zero_grad()
        real_images = data[0].to(device)
        b_size = real_images.size(0)

        label_real = torch.ones(b_size, device=device)
        label_fake = torch.zeros(b_size, device=device)


        output_real = discriminator(real_images)
        loss_real = criterion(output_real, label_real)
        loss_real.backward()


        noise = torch.randn(b_size, 100, 1, 1, device=device)
        fake_images = generator(noise)
        output_fake = discriminator(fake_images.detach())
        loss_fake = criterion(output_fake, label_fake)
        loss_fake.backward()

        discriminator_optimizer.step()


        generator.zero_grad()
        output_fake_for_G = discriminator(fake_images)

        loss_G = criterion(output_fake_for_G, label_real)
        loss_G.backward()
        generator_optimizer.step()

        G_losses.append(loss_G.item())
        D_losses.append(loss_real.item() + loss_fake.item())

        if i % 20 == 0:
            print(f'[{epoch + 1}/{epochs}][{i}/{len(dataloader)}] Loss_D: {(loss_real+loss_fake).item():.4f} Loss_G: {loss_G.item():.4f}')

    if (epoch + 1) % 5 == 0:
        score = calculate_fid(generator, epoch, device, n_images=1000)
        fid_scores.append(score)
        print(f"Epoch {epoch} FID: {score}")
        torch.save(fid_scores, 'fid_history.pth')

    if (epoch + 1) % 10 == 0:
        torch.save(generator.state_dict(), f'generator_epoch_{epoch+1}.pth')
        torch.save(discriminator.state_dict(), f'discriminator_epoch_{epoch+1}.pth')
        torch.save({
            'G_losses': G_losses,
            'D_losses': D_losses,
            'epochs': epochs
        }, 'training_stats.pth')
        print(f"Checkpoint saved: generator_epoch_{epoch+1}.pth")
        print(f"Checkpoint saved: discriminator_epoch_{epoch+1}.pth")

    with torch.no_grad():
        fake = generator(fixed_noise).detach().cpu()

    grid = vutils.make_grid(fake, padding=2, normalize=True)
    plt.figure(figsize=(8, 8))
    plt.axis("off")
    plt.title(f"Epoch {epoch + 1}")
    plt.imshow(np.transpose(grid, (1, 2, 0)))
    plt.savefig(f"{output_dir}/plot_epoch_{epoch + 1:04d}.png")
    plt.show()

