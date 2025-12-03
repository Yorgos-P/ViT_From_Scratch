from ViT_Model.train_one_epoch import train_one_epoch
from ViT_Model.dataset_loader import train_loader,val_loader
from ViT_Model.ViT import ViT
from ViT_Model.validation_loop import validation
import torch
import torch.nn as nn 

cfg = {
    "img_size": 224,
    "patch_size": 16,
    "embed_dim": 384,
    "heads": 6,
    "drop_rate": 0.3,
    "depth": 12,
    "num_classes": 100
}

model = ViT(cfg)
state = torch.load("vit_pretrained.pth", map_location="cpu")
model.load_state_dict(state, strict=False)

def train(lr, num_epochs, device = "cpu", checkpoint_path = "checkpoints/vit_best.pth"):
    train_set = train_loader
    val_set = val_loader
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.to(device)
    best_val_loss = float('inf')
    criterion = nn.CrossEntropyLoss()

    for epoch in range(num_epochs):
        train_loss, train_accuracy = train_one_epoch(model, loader = train_set, criterion = criterion, optimizer = optimizer, device = device)
        print(f"Epoch{epoch+1}/{num_epochs}: Train Loss = {train_loss: .4f}, Train Acc = {train_accuracy: .4f}")
        val_loss, val_accuracy = validation(model, loader = val_set, criterion = nn.CrossEntropyLoss(), device = device)
        print(f"Epoch{epoch+1}/{num_epochs}: Val Loss = {val_loss: .4f}, Val Acc = {val_accuracy: .4f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Saved new best model with val_loss = {val_loss:.4f}")
    print("Training Complete")
    return model

print(train(lr = 1e-4, num_epochs = 1))



