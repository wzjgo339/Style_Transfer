import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class VGGNet(nn.Module):
    def __init__(self):
        super(VGGNet, self).__init__()
        # 修正的VGG19层索引，对应于论文中的conv1_1, conv2_1, conv3_1, conv4_1, conv5_1
        self.select = [0, 5, 10, 19, 28]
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

class StyleTransferModel(nn.Module):
    def __init__(self):
        super(StyleTransferModel, self).__init__()
        self.vgg = VGGNet()
        
    def gram_matrix(self, tensor):
        b, c, h, w = tensor.size()
        features = tensor.view(b, c, h * w)
        gram = torch.bmm(features, features.transpose(1, 2))
        return gram.div(c * h * w)
    
    def content_loss(self, content_features, target_features):
        return F.mse_loss(content_features, target_features)
    
    def style_loss(self, style_grams, target_features, style_weights):
        loss = 0
        for i, target_feature in enumerate(target_features):
            if i < len(style_weights) and i < len(style_grams):
                target_gram = self.gram_matrix(target_feature)
                style_gram = style_grams[i]
                # 确保张量形状匹配
                if target_gram.shape == style_gram.shape:
                    layer_loss = F.mse_loss(target_gram, style_gram)
                    if torch.isnan(layer_loss) or torch.isinf(layer_loss):
                        continue  # 跳过无效值
                    loss += style_weights[i] * layer_loss
        return loss
    
    def total_variation_loss(self, image):
        tv_loss = torch.mean(torch.abs(image[:, :, 1:, :] - image[:, :, :-1, :])) + \
                  torch.mean(torch.abs(image[:, :, :, 1:] - image[:, :, :, :-1]))
        return tv_loss