import torch
import torch.nn as nn
from segmentation_models_pytorch import DeepLabV3, UnetPlusPlus, Unet


class SegmentationModelWrapper(nn.Module):
    """包装器类，确保所有模型的输出格式一致"""

    def __init__(self, model, num_classes=2):
        super().__init__()
        self.model = model
        self.num_classes = num_classes

    def forward(self, x):
        return self.model(x)


def create_deeplabv3(in_channels=3, num_classes=2, encoder_name='resnet34', encoder_depth=5,
                     encoder_weights='imagenet'):
    model = DeepLabV3(
        encoder_name=encoder_name,
        encoder_depth=encoder_depth,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=num_classes,
        activation=None  # 我们会在损失函数中处理激活
    )
    return SegmentationModelWrapper(model, num_classes)


def create_unetplusplus(in_channels=3, num_classes=2, encoder_name='resnet34', encoder_depth=5,
                        encoder_weights='imagenet'):
    model = UnetPlusPlus(
        encoder_name=encoder_name,
        encoder_depth=encoder_depth,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=num_classes,
        activation=None
    )
    return SegmentationModelWrapper(model, num_classes)


def create_attention_unet(in_channels=3, num_classes=2, encoder_name='resnet34'):
    model = Unet(
        encoder_name=encoder_name,
        encoder_weights='imagenet',
        in_channels=in_channels,
        classes=num_classes,
        activation=None,
        decoder_attention_type='scse'  # 使用空间和通道注意力
    )
    return model


def create_model(model_name, in_channels=3, num_classes=2):
    if model_name == 'deeplabv3':
        return DeepLabV3(
            encoder_name='resnet34',
            encoder_weights='imagenet',
            in_channels=in_channels,
            classes=num_classes,
            activation=None
        )
    elif model_name == 'unetplusplus':
        return UnetPlusPlus(
            encoder_name='resnet34',
            encoder_weights='imagenet',
            in_channels=in_channels,
            classes=num_classes,
            activation=None
        )
    elif model_name == 'attention_unet':
        # 使用SMP提供的带注意力的UNet
        return Unet(
            encoder_name='resnet34',
            encoder_weights='imagenet',
            in_channels=in_channels,
            classes=num_classes,
            activation=None,
            decoder_attention_type='scse'
        )
        # 或者使用我们自定义的AttentionUNet
        # return AttentionUNet(in_channels, num_classes)
    else:
        raise ValueError(f"Unknown model name: {model_name}")

# 测试模型输出形状是否一致
if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_tensor = torch.rand(4, 3, 256, 512).to(device)

    # 创建各种模型
    models = {
        'deeplabv3': create_deeplabv3(),
        'unetplusplus': create_unetplusplus(),
        'attention_unet': create_attention_unet(),
    }

    # 测试每个模型
    for name, model in models.items():
        model = model.to(device)
        output = model(input_tensor)
        print(f"{name} output shape: {output.shape}")