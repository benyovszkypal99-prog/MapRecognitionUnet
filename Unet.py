import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torch import optim
import os
from torchvision import transforms
from torch.utils.data import DataLoader
from SegmentationDataset import SegmentationDataset
from Net import Net, center_crop_to_match

from PIL import Image

def load_data(path):
    # The os.path.join return with the concatenation of
    # path and the filename
    return np.load(os.path.join(path, 'train_map.npy')), \
           np.load(os.path.join(path, 'train_mask.npy')), \
           np.load(os.path.join(path, 'test_map.npy')),\
           np.load(os.path.join(path, 'test_mask.npy'))
# np.load will load the given file to the memory.

# With the previously defined method we can load the data
train_img, train_mask, test_img, test_mask = load_data('./')

# Print the loaded numpy array shapes
print(train_img.shape)
print(train_mask.shape)
print(test_img.shape)
print(test_mask.shape)

# Normalization parameters
# Calculate mean and std on training set by keeping channel dimension
image_means = (train_img/255).mean(axis=(0, 1, 2)) # keep channel dimension
image_stds = (train_img/255).std(axis=(0, 1, 2))


# Training transformations for images (no augmentation)
train_transforms = transforms.ToTensor()


# Test transformations for images (no augmentation)
test_transforms = transforms.ToTensor()

# Create datasets
train_dataset = SegmentationDataset(train_img, train_mask, transform = train_transforms,
                                    normalization_params=(image_means, image_stds))

test_dataset = SegmentationDataset(test_img, test_mask, transform = test_transforms,
                                    normalization_params=(image_means, image_stds))

len(train_dataset)

# Hyperparameters
epochs= 100
batch_size=16
lr=0.001

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

img, mask = train_dataset[1]

print(img.shape)
print(mask.shape)

model = Net(3,3)
print(model)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f'The model has {count_parameters(model):,} trainable parameters')

optimizer = optim.Adam(model.parameters(), lr=lr)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

criterion = nn.MSELoss()

model = model.to(device)
criterion = criterion.to(device)

train_losses = []
test_losses = []

best_test_loss = float('inf')

for epoch in range(epochs):
    train_loss = 0.0
    model.train()

    for batch_idx, (imgs, true_masks) in enumerate(train_loader):
        # Fill in training commands
        imgs = imgs.to(device, dtype=torch.float32)
        true_masks = true_masks.to(device, dtype=torch.float32)

        masks_pred = model(imgs)

        true_masks_cropped = center_crop_to_match(true_masks, masks_pred)

        loss = criterion(masks_pred, true_masks_cropped)
        train_loss += loss.item()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


    avg_train_loss = train_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{epochs} Loss: {avg_train_loss}")
    train_losses.append(avg_train_loss)

    # Validation phase
    model.eval()
    test_loss = 0.0

    with torch.no_grad():
        for batch_idx, (imgs, true_masks) in enumerate(test_loader):
            # Fill in validation commands
            imgs = imgs.to(device, dtype=torch.float32)
            true_masks = true_masks.to(device, dtype=torch.float32)

            masks_pred = model(imgs)

            true_masks_cropped = center_crop_to_match(true_masks, masks_pred)
            loss = criterion(masks_pred, true_masks_cropped)
            test_loss += loss.item()

    avg_test_loss = test_loss / len(test_loader)
    print(f"Epoch {epoch+1}/{epochs} Test Loss: {avg_test_loss}")
    test_losses.append(avg_test_loss)

    # Save best model
    if avg_test_loss < best_test_loss:
        best_test_loss = avg_test_loss
        torch.save(model.state_dict(), './best_model.pth')

  # Print progress
    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}] - "
            f"Train Loss: {avg_train_loss:.4f}, "
            f"Test Loss: {avg_test_loss:.4f}")

# Load best model
model.load_state_dict(torch.load('./best_model.pth'))
model.eval()

# Get a batch for visualization
test_batch = next(iter(test_loader))
images = test_batch[0].to(device)
masks = test_batch[1].to(device)

with torch.no_grad():
    predictions = model(images)

# Denormalize images for visualization
def denormalize(tensor, mean, std):
    """Denormalize tensor for visualization"""
    tensor = tensor.clone()
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return tensor

# Visualize results
fig, axes = plt.subplots(min(10, batch_size), 3, figsize=(12, 4 * min(10, batch_size)))
if min(10, batch_size) == 1:
    axes = axes.reshape(1, -1)

for i in range(min(10, len(images))):
    # Denormalize and convert to displayable format
    img = denormalize(images[i].cpu(), image_means, image_stds)
    img = img.permute(1, 2, 0).numpy()
    img = np.clip(img, 0, 1)

    axes[i, 0].imshow(img)
    axes[i, 0].set_title('Input Image')
    axes[i, 0].axis('off')

    # Prediction
    pred = predictions[i].cpu().permute(1, 2, 0).numpy()
    pred = np.clip(pred, 0, 1)
    axes[i, 1].imshow(pred)
    axes[i, 1].set_title('Prediction')
    axes[i, 1].axis('off')

    # Ground truth
    gt = masks[i].cpu().permute(1, 2, 0).numpy()
    axes[i, 2].imshow(gt)
    axes[i, 2].set_title('Ground Truth')
    axes[i, 2].axis('off')

plt.tight_layout()
plt.show()