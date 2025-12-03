import torch
def validation(model, loader, criterion, device):
    model.eval()
    avg_loss_batch = 0
    acc = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels) #avg per batch loss
            preds = logits.argmax(dim = 1)
            acc += (preds == labels).sum().item()
            avg_loss_batch += images.size(0) * loss.item()
            total += images.size(0)
    return avg_loss_batch/total, acc/total


        