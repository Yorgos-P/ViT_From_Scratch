

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    avg_loss = 0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step() #up to here we have computed gradients and applied backprop

        avg_loss += images.size(0) * loss.item() #Average per sample loss
        preds = logits.argmax(dim = 1)
        correct += (preds == labels).sum().item()
        total += images.size(0)
    avg_per_sample_loss = avg_loss / total
    avg_per_sample_acc = correct/total
    return avg_per_sample_loss, avg_per_sample_acc





