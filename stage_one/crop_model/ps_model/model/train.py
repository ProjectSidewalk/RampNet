import os
import random
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt
import io

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from rampnet.crop_dataset import KeypointDataset
from rampnet.model import KeypointModel
from rampnet.stage1_labels import mark_version, warn_unless_marked

torch.manual_seed(42)
random.seed(42)

IMAGE_TARGET_DIMS = (1024, 352)

transform = transforms.Compose([
    transforms.Resize(IMAGE_TARGET_DIMS), 
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

HEATMAP_SIZE = (256, 88)

train_dataset = KeypointDataset(
    root_dir='../data/dataset_1/train', 
    transform=transform, 
    heatmap_size=HEATMAP_SIZE,
    image_target_dims=IMAGE_TARGET_DIMS,
    sigma=12,
    apply_horizontal_flip=True
)
val_dataset = KeypointDataset(
    root_dir='../data/dataset_1/val', 
    transform=transform, 
    heatmap_size=HEATMAP_SIZE,
    image_target_dims=IMAGE_TARGET_DIMS,
    sigma=12,
    apply_horizontal_flip=False
)

print(f"Stage 1 label version: {train_dataset.label_version}")
warn_unless_marked("../data/dataset_1/label_version", train_dataset.label_version)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=4)

model = KeypointModel(heatmap_size=HEATMAP_SIZE, pretrained_backbone=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

os.makedirs("peek_training", exist_ok=True)

num_epochs = 100 
best_val_loss = float('inf')

def unnormalize(img_tensor):
    
    mean = torch.tensor([0.485, 0.456, 0.406], device=img_tensor.device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=img_tensor.device).view(3, 1, 1)
    return img_tensor * std + mean

for epoch in range(num_epochs):
    model.train()
    train_loss = 0.0
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
    for images, target_heatmaps, _ in progress_bar: 
        images = images.to(device)
        target_heatmaps = target_heatmaps.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, target_heatmaps)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item() * images.size(0)
        progress_bar.set_postfix(loss=loss.item())
    train_loss /= len(train_loader.dataset)
    
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for images, target_heatmaps, _ in val_loader: 
            images = images.to(device)
            target_heatmaps = target_heatmaps.to(device)
            outputs = model(images)
            loss = criterion(outputs, target_heatmaps)
            val_loss += loss.item() * images.size(0)
    val_loss /= len(val_loader.dataset)
    
    print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
    
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "best_model.pth")
        mark_version("best_model.pth.label_version", train_dataset.label_version)
        print("Best model saved!")
    
    
    model.eval()
    rand_idx = random.randint(0, len(val_dataset) - 1)
    
    image_tensor_vis, _, keypoints_for_vis = val_dataset[rand_idx] 
    
    with torch.no_grad():
        
        pred_heatmap = model(image_tensor_vis.unsqueeze(0).to(device)).cpu().numpy()[0, 0]
    
    
    
    img_vis = unnormalize(image_tensor_vis.cpu()).clamp(0, 1) 
    img_pil = transforms.ToPILImage()(img_vis) 
    
    
    
    
    draw = ImageDraw.Draw(img_pil)
    for kp_vis in keypoints_for_vis: 
        if kp_vis[0] == -1 and kp_vis[1] == -1: 
            continue
        
        x, y = kp_vis[0], kp_vis[1]
        draw.ellipse((x-5, y-5, x+5, y+5), fill=(255, 0, 0))

    
    heatmap_normalized = (pred_heatmap - pred_heatmap.min()) / (pred_heatmap.max() - pred_heatmap.min() + 1e-8)

    
    fig, ax = plt.subplots(figsize=(pred_heatmap.shape[1]/100, pred_heatmap.shape[0]/100)) 
    ax.imshow(heatmap_normalized, cmap='jet', interpolation='nearest')
    ax.axis('off')

    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
    plt.close(fig)
    buf.seek(0)
    
    heatmap_pil = Image.open(buf)
    heatmap_pil = heatmap_pil.convert("RGBA") 

    
    
    heatmap_pil_resized = heatmap_pil.resize((img_pil.width, img_pil.height))
    
    
    
    r, g, b, a = heatmap_pil_resized.split()
    alpha_value = 90 
    new_alpha = Image.eval(a, lambda x: int(alpha_value * (x/255))) 
    heatmap_pil_transparent = Image.merge('RGBA', (r, g, b, new_alpha))

    
    img_pil.paste(heatmap_pil_transparent, (0, 0), heatmap_pil_transparent)

    img_pil.save(f"peek_training/{epoch+1}.jpg")
    print(f"Saved visualization to peek_training/{epoch+1}.jpg")