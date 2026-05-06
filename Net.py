import torch
import torch.nn as nn

class Net(nn.Module):
    """
    U-Net architecture for semantic segmentation

    The network consists of:
    - Encoder (contracting path): 4 downsampling blocks
    - Bottleneck: deepest layer with most channels
    - Decoder (expanding path): 4 upsampling blocks with skip connections
    - Output: 1x1 convolution for final segmentation map
    """

    def __init__(self, in_channels, out_channels):
        """
        Args:
            in_channels: number of input channels (e.g., 3 for RGB)
            out_channels: number of output channels (number of classes)
        """
        super(Net, self).__init__()

        # Encoder (downsampling path)
        self.conv1 = double_conv(in_channels, 64)
        self.down1 = down_sample(64, 128)
        self.down2 = down_sample(128, 256)
        self.down3 = down_sample(256, 512)
        self.down4 = down_sample(512, 1024)

        # Decoder (upsampling path)
        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.conv_up1 = double_conv(1024, 512)

        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.conv_up2 = double_conv(512, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.conv_up3 = double_conv(256, 128)

        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.conv_up4 = double_conv(128, 64)

        # Output layer
        self.out = out_conv(64, out_channels)

    def forward(self, x):
        """
        Forward pass through U-Net

        Args:
            x: input tensor of shape (batch, channels, height, width)

        Returns:
            output tensor of shape (batch, out_channels, height, width)
        """
        # Encoder path - save intermediate outputs for skip connections
        conv1 = self.conv1(x)
        conv2 = self.down1(conv1)
        conv3 = self.down2(conv2)
        conv4 = self.down3(conv3)
        conv5 = self.down4(conv4)


        # Decoder path with skip connections
        # Up 1: Upsample and concatenate with conv4
        x = self.up1(conv5)
        conv4_cropped = center_crop_to_match(conv4, x)
        x = torch.cat([conv4_cropped, x], dim=1)
        x = self.conv_up1(x)

        # Up 2: Upsample and concatenate with conv3
        x = self.up2(x)
        conv3_cropped = center_crop_to_match(conv3, x)
        x = torch.cat([conv3_cropped, x], dim=1)
        x = self.conv_up2(x)

        # Up 3: Upsample and concatenate with conv2
        x = self.up3(x)
        conv2_cropped = center_crop_to_match(conv2, x)
        x = torch.cat([conv2_cropped, x], dim=1)
        x = self.conv_up3(x)

        # Up 4: Upsample and concatenate with conv1
        x = self.up4(x)
        conv1_cropped = center_crop_to_match(conv1, x)
        x = torch.cat([conv1_cropped, x], dim=1)
        x = self.conv_up4(x)

        # Output layer
        x = self.out(x)

        return x

def double_conv(in_channels, out_channels):
    """
    Two 3x3 convolution layers followed by ReLU activation
    This is the basic building block used throughout U-Net

    Args:
        in_channels: number of input channels
        out_channels: number of output channels

    Returns:
        nn.Sequential module with double convolution
    """
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    )

def down_sample(in_channels, out_channels):
    """
    Down sampling block for encoder path
    MaxPool followed by double convolution

    Args:
        in_channels: number of input channels
        out_channels: number of output channels

    Returns:
        nn.Sequential module with downsampling
    """
    return nn.Sequential(
        double_conv(in_channels, out_channels),
        nn.MaxPool2d(2)
    )

def out_conv(in_channels, out_channels):
    """
    Final 1x1 convolution to map to desired number of output channels

    Args:
        in_channels: number of input channels
        out_channels: number of output channels (number of classes)

    Returns:
        nn.Conv2d layer
    """
    return nn.Conv2d(in_channels, out_channels, kernel_size=1)


def center_crop_to_match(source, target):
    """
    Center-crop `source` to the same spatial size as `target`.
    """
    _, _, h, w = target.shape
    _, _, H, W = source.shape
    diffY = H - h
    diffX = W - w
    source = source[:, :, diffY // 2 : H - diffY//2-diffY%2,
                           diffX // 2 : W - diffX // 2 - diffX%2]
    return source

