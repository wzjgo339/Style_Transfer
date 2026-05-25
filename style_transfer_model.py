import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from utils import gram_matrix

# VGG19 feature layer indices corresponding to
# conv1_1, conv2_1, conv3_1, conv4_1, conv5_1
VGG_LAYERS = [0, 5, 10, 19, 28]


class VGGNet(nn.Module):
    """VGG19 feature extractor that returns intermediate layer activations."""

    def __init__(self):
        super().__init__()
        self.select = VGG_LAYERS
        self.vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
        for param in self.vgg.parameters():
            param.requires_grad = False

    def forward(self, x):
        features = []
        for i, module in enumerate(self.vgg):
            x = module(x)
            if i in self.select:
                features.append(x)
        return features


class ContentLoss(nn.Module):
    """Computes MSE content loss against a target feature map."""

    def __init__(self, target):
        super().__init__()
        self.target = target.detach()
        self.loss_fn = nn.MSELoss()
        self.loss = 0

    def forward(self, input):
        self.loss = self.loss_fn(input, self.target)
        return input


class StyleLoss(nn.Module):
    """Computes MSE style loss from Gram matrices."""

    def __init__(self, target_gram):
        super().__init__()
        self.target = target_gram.detach()
        self.loss_fn = nn.MSELoss()
        self.loss = 0

    def forward(self, input):
        G = gram_matrix(input)
        self.loss = self.loss_fn(G, self.target)
        return input


class Normalization(nn.Module):
    """Applies ImageNet normalization (subtract mean, divide by std)."""

    def __init__(self, mean, std):
        super().__init__()
        self.mean = torch.tensor(mean).clone().detach().view(-1, 1, 1)
        self.std = torch.tensor(std).clone().detach().view(-1, 1, 1)

    def forward(self, img):
        return (img - self.mean.to(img.device)) / self.std.to(img.device)


class StyleTransferModel(nn.Module):
    """High-level model wrapper with functional loss methods."""

    def __init__(self):
        super().__init__()
        self.vgg = VGGNet()

    def gram_matrix(self, tensor):
        return gram_matrix(tensor)

    def content_loss(self, content_features, target_features):
        return F.mse_loss(content_features, target_features)

    def style_loss(self, style_grams, target_features, style_weights):
        loss = 0
        for i, target_feature in enumerate(target_features):
            if i < len(style_weights) and i < len(style_grams):
                target_gram = self.gram_matrix(target_feature)
                style_gram = style_grams[i]
                if target_gram.shape == style_gram.shape:
                    layer_loss = F.mse_loss(target_gram, style_gram)
                    if torch.isnan(layer_loss) or torch.isinf(layer_loss):
                        continue
                    loss += style_weights[i] * layer_loss
        return loss

    def total_variation_loss(self, image):
        tv_loss = torch.mean(torch.abs(image[:, :, 1:, :] - image[:, :, :-1, :])) + \
                  torch.mean(torch.abs(image[:, :, :, 1:] - image[:, :, :, :-1]))
        return tv_loss
