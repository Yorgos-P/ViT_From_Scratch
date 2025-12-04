from torchvision.datasets import ImageFolder
from torchvision import transforms
from torch.utils.data import DataLoader

img_size = 224
mean = [0.48, 0.51, 0.53]
std = [0.195, 0.19, 0.21]
train_tfms = transforms.Compose([
    transforms.Resize((img_size, img_size), interpolation = transforms.InterpolationMode.BILINEAR),
    transforms.RandomHorizontalFlip(p = 0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)
])

val_tfms = transforms.Compose([
    transforms.Resize((img_size, img_size), interpolation = transforms.InterpolationMode.BILINEAR),
    transforms.ToTensor(),
    transforms.Normalize(mean, std)


])

train_ds = ImageFolder("ViT_From_Scratch/aircraft-dataset/train", transform = train_tfms)
val_ds = ImageFolder("ViT_From_Scratch/aircraft-dataset/val", transform = val_tfms)

train_loader = DataLoader(train_ds, batch_size = 128, shuffle = True)
val_loader = DataLoader(val_ds, batch_size = 128, shuffle = False)

