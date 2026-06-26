import torch
from torchvision import datasets, transforms
import hyperparameters as hp

image_transform = transforms.Compose([
    transforms.Resize((hp.img_res, hp.img_res)),
    transforms.ToTensor(),
    transforms.Normalize([0.5] * hp.img_chn, [0.5] * hp.img_chn),
    transforms.Lambda(lambda x: x * hp.img_scl),
])

image_dataset = datasets.ImageFolder(
    root=hp.dataset_path,
    transform=image_transform,
)

image_loader = torch.utils.data.DataLoader(
    image_dataset,
    batch_size=hp.batch_size,
    shuffle=True,
    drop_last=True,
    num_workers=8,
    pin_memory=torch.cuda.is_available(),
)