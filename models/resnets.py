import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

################### Basic Block resnets like 18 and 34 (not need bottleneck that reduce dim before the 3x3 conv) ###################


# Basic block used by ResNet18 and ResNet34, that have 2 convs.
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


# ResNet generic class
class BasicBlockResNet(nn.Module):
    def __init__(self, block, layers, input_channels=3, num_classes=1):
        super(BasicBlockResNet, self).__init__()
        # The initial conv->bn->relu->maxpool that every resnet has:
        self.in_channels = 64
        self.conv1 = nn.Conv2d(
            input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # The 4 layers that each resnet have with different number of blocks and channels:
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # layer4 outputted intermediate_channels * expansion channels, and avgpool makes each channel 1 scalar
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.in_channels,
                    out_channels * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels * block.expansion),
            )

        layers = []
        # First layer might need downsample, depends if input channels=output channels or stride
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        # now input channels grew by expansion factor
        self.in_channels = out_channels * block.expansion
        # create the rest of the blocks
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        # conv1->bn1->relu->maxpool = initial resnet conv.
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        # the 4 layers special for each resnet:
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x


def ResNet18(input_channels=3, num_classes=1):
    return BasicBlockResNet(BasicBlock, [2, 2, 2, 2], input_channels, num_classes)


def ResNet34(input_channels=3, num_classes=1):
    return BasicBlockResNet(BasicBlock, [3, 4, 6, 3], input_channels, num_classes)


################### Bottleneck Block resnets like 50, 101 and 152 (need bottleneck that reduce dim before the 3x3 conv) ###################


class Bottleneck(nn.Module):
    """
    Bottleneck for deep resnets like 50, 101, 152 that have 3 convs in each block,
    so before the big 3x3 conv we reduce the dim with 1x1 conv then expand it back
    with 1x1 conv.
    """

    expansion = 4  # cause channels are 4 times bigger than input

    def __init__(self, in_channels, out_channels, i_downsample=None, stride=1):
        """
        i_downsample: downsample layer to match the dimensions of the input x
        """
        super(Bottleneck, self).__init__()

        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, stride=1, padding=0
        )
        self.batch_norm1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=stride, padding=1
        )
        self.batch_norm2 = nn.BatchNorm2d(out_channels)

        self.conv3 = nn.Conv2d(
            out_channels,
            out_channels * self.expansion,
            kernel_size=1,
            stride=1,
            padding=0,
        )
        self.batch_norm3 = nn.BatchNorm2d(out_channels * self.expansion)

        self.i_downsample = i_downsample
        self.stride = stride
        self.relu = nn.ReLU()

    def forward(self, x):
        # save for later residual connection
        identity = x.clone()
        # conv1
        x = self.relu(self.batch_norm1(self.conv1(x)))
        # conv2
        x = self.relu(self.batch_norm2(self.conv2(x)))
        # conv3
        x = self.conv3(x)
        x = self.batch_norm3(x)

        # downsample if needed
        if self.i_downsample is not None:
            identity = self.i_downsample(identity)
        # If block downsample the input resolution - need downsample before adding output to input
        x += identity
        x = self.relu(x)

        return x


class BottleneckResNet(nn.Module):
    def __init__(self, block, layers, image_channels, num_classes):
        super(BottleneckResNet, self).__init__()
        self.in_channels = 64
        # Every resnet opens in this conv->bn->relu->maxpool before the blocks:
        self.conv1 = nn.Conv2d(
            image_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # All the 4 layers that are after the initial conv layer:
        # all resnets>=50 have the 64 125 256 512 channels for the 4 intermediate channels
        self.layer1 = self._make_layer(  # intermediate_channels is the 2 first convs kernels number
            block, layers[0], intermediate_channels=64, stride=1
        )
        self.layer2 = self._make_layer(
            block, layers[1], intermediate_channels=128, stride=2
        )
        self.layer3 = self._make_layer(
            block, layers[2], intermediate_channels=256, stride=2
        )
        self.layer4 = self._make_layer(
            block, layers[3], intermediate_channels=512, stride=2
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # layer4 output intermediate_channels * 4 channels cause of the expansion factor
        self.fc = nn.Linear(512 * 4, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = x.reshape(x.shape[0], -1)
        x = self.fc(x)

        return x

    # will create layer like each of the 4 layers in the image
    def _make_layer(self, block, num_residual_blocks, intermediate_channels, stride):
        """
        intermediate_channels: starting conv kernels num. will be mul by expansion factor so that
        if 4 for example, it will be 64 64 256,  or 256 256 1024, or 512 512 2048
        """
        identity_downsample = None
        layers = []

        # Either if we half the input space for ex, 56x56 -> 28x28 (stride=2), or channels changes
        # we need to adapt the Identity (skip connection) so it will be able to be added
        # to the layer that's ahead. so if there is stride or channels change we need downsample
        if stride != 1 or self.in_channels != intermediate_channels * 4:
            identity_downsample = nn.Sequential(
                nn.Conv2d(
                    self.in_channels,
                    intermediate_channels * 4,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(intermediate_channels * 4),
            )

        # first block, will expand input by expansion factor. So also need downsample
        # cause input channels mul by expansion factor.
        layers.append(
            block(self.in_channels, intermediate_channels, identity_downsample, stride)
        )

        # The expansion size is always 4 for ResNet 50,101,152,
        # so after first block this is our in_channels:
        self.in_channels = intermediate_channels * 4

        # After first block - we are already in the intermediate channel num (256 for example for layer1 and resnet50)
        # so next block will have for resnet50: 64 64 256 so input channels=output channels=256 so not need downsample
        for i in range(num_residual_blocks - 1):
            layers.append(block(self.in_channels, intermediate_channels))

        return nn.Sequential(*layers)


def ResNet50(img_channel=3, num_classes=1000):
    return BottleneckResNet(Bottleneck, [3, 4, 6, 3], img_channel, num_classes)


def ResNet101(img_channel=3, num_classes=1000):
    return BottleneckResNet(Bottleneck, [3, 4, 23, 3], img_channel, num_classes)


def ResNet152(img_channel=3, num_classes=1000):
    return BottleneckResNet(Bottleneck, [3, 8, 36, 3], img_channel, num_classes)


if __name__ == "__main__":
    # Test the resnets
    resnet18 = ResNet18()
    resnet34 = ResNet34()

    inp = torch.randn(1, 3, 224, 224)
    print(resnet18(inp).shape)
    print(resnet34(inp).shape)

    resnet50 = ResNet50()
    resnet101 = ResNet101()
    resnet152 = ResNet152()

    inp = torch.randn(1, 3, 224, 224)
    print(resnet50(inp).shape)
    print(resnet101(inp).shape)
    print(resnet152(inp).shape)
