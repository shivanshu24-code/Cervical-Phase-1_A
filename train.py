# train_phase1.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
import os

from dataset import CervicalDataset
from model import CNN_AreaAware

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

DATA_ROOT = r"C:\Users\Dr-ShalluSharma\Desktop\Cervical_Dataset-2026\cervical_dataset-2026\cervical_dataset"

train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

train_ds = CervicalDataset(os.path.join(DATA_ROOT, "train"), train_tf)
val_ds   = CervicalDataset(os.path.join(DATA_ROOT, "validation"), val_tf)

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

model = CNN_AreaAware().to(device)

# 🔒 Freeze CNN backbone
for p in model.cnn.parameters():
    p.requires_grad = False

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=1e-3
)

EPOCHS = 20

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
    for imgs, labels in loop:
        imgs, labels = imgs.to(device), labels.to(device)

        logits = model(imgs)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        loop.set_postfix(loss=loss.item())

    print(f"Epoch {epoch+1}: Avg Loss = {total_loss/len(train_loader):.4f}")

os.makedirs("results", exist_ok=True)
torch.save(model.state_dict(), "results/phase1_cnn_area.pth")
print("✅ Phase-1 model saved")
