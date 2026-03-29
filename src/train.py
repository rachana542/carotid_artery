import torch
from torch.utils.data import DataLoader
from dataset import CarotidDataset
from model import UNet

device = "cuda" if torch.cuda.is_available() else "cpu"

train_data = CarotidDataset("data/processed/cca/train/images",
                            "data/processed/cca/train/masks")

val_data = CarotidDataset("data/processed/cca/val/images",
                          "data/processed/cca/val/masks")

train_loader = DataLoader(train_data, batch_size=8, shuffle=True)
val_loader = DataLoader(val_data, batch_size=8)

model = UNet().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# 🔥 Better loss for segmentation
loss_fn = torch.nn.BCELoss()

for epoch in range(10):
    model.train()
    total_loss = 0

    for imgs, masks in train_loader:
        imgs, masks = imgs.to(device), masks.to(device)

        preds = model(imgs)
        loss = loss_fn(preds, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}")

torch.save(model.state_dict(), "output/models/unet.pth")