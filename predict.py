# predict.py
import torch
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import transforms
import os

from dataset import CervicalDataset
from model import CNN_AreaAware

device = "cuda" if torch.cuda.is_available() else "cpu"

DATA_ROOT = r"C:\Users\Dr-ShalluSharma\Desktop\Cervical_Dataset-2026\cervical_dataset-2026\cervical_dataset"
MODEL_PATH = "results/phase1_cnn_area.pth"

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

ds = CervicalDataset(os.path.join(DATA_ROOT, "validation"), tf)
loader = DataLoader(ds, batch_size=64, shuffle=False)

model = CNN_AreaAware().to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

records = []

with torch.no_grad():
    for imgs, labels in loader:
        imgs = imgs.to(device)
        logits = model(imgs)
        probs = torch.softmax(logits, dim=1)
        preds = probs.argmax(1)

        for i in range(len(labels)):
            records.append({
                "label": labels[i].item(),
                "pred": preds[i].item(),
                "p0": probs[i,0].item(),
                "p1": probs[i,1].item(),
                "p2": probs[i,2].item()
            })

os.makedirs("results", exist_ok=True)
pd.DataFrame(records).to_csv("results/metrics.csv", index=False)
print("✅ metrics.csv saved")
