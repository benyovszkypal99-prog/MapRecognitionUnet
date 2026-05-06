import numpy as np
from torchvision import transforms
from torch.utils.data import Dataset

from PIL import Image


class SegmentationDataset(Dataset):
    """
    PyTorch Dataset for loading segmentation data with torchvision transformations
    """

    def __init__(self, images, masks, transform=None, normalization_params = None):
        """
        Args:
            images: numpy array of images
            masks: numpy array of masks
            transform: torchvision transforms for images
            normalization params: mean and std for normalization in an array
        """
        # init class variables
        self.images = images
        self.masks = masks
        self.transform = transform
        self.normalization_params = normalization_params

    def __len__(self):
        return self.images.shape[0]

    def __getitem__(self, idx):
        image = self.images[idx]
        mask = self.masks[idx]

        image = Image.fromarray(image.astype(np.uint8))
        mask = Image.fromarray(mask.astype(np.uint8))

        if self.transform:
          image = self.transform(image)
          mask = self.transform(mask)

        if self.normalization_params:
          normalize = transforms.Normalize(
              mean = self.normalization_params[0],
              std = self.normalization_params[1]
          )
          image = normalize(image)

        return image, mask