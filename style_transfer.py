import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import copy
import time

class StyleTransfer:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        
        # 加载预训练的VGG19
        self.cnn = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features.to(device).eval()
        
        # 冻结参数
        for param in self.cnn.parameters():
            param.requires_grad = False
            
        # 定义要使用的层
        self.content_layers = ['conv_4']
        self.style_layers = ['conv_1', 'conv_2', 'conv_3', 'conv_4', 'conv_5']
        
        # 优化的图像变换
        self.loader = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor()
        ])
        
        self.unloader = transforms.ToPILImage()
        
    def load_image(self, image_name):
        """加载并预处理图像"""
        image = Image.open(image_name).convert('RGB')
        image = self.loader(image).unsqueeze(0)
        return image.to(self.device, torch.float)
    
    def save_image(self, tensor, path):
        """保存结果图像"""
        image = tensor.cpu().clone()
        image = image.squeeze(0)
        image = self.unloader(image)
        image.save(path)
        print(f'图像已保存到: {path}')
    
    def gram_matrix(self, input):
        """计算Gram矩阵"""
        b, c, h, w = input.size()
        features = input.view(b * c, h * w)
        G = torch.mm(features, features.t())
        return G.div(b * c * h * w)
    
    def get_style_model_and_losses(self, cnn, normalization_mean, normalization_std,
                                   style_img, content_img):
        """构建风格迁移模型和损失函数"""
        cnn = copy.deepcopy(cnn)
        
        # 归一化层
        normalization = Normalization(normalization_std, normalization_mean).to(self.device)
        
        content_losses = []
        style_losses = []
        
        model = nn.Sequential(normalization)
        
        i = 0
        for layer in cnn.children():
            if isinstance(layer, nn.Conv2d):
                i += 1
                name = f'conv_{i}'
            elif isinstance(layer, nn.ReLU):
                name = f'relu_{i}'
                layer = nn.ReLU(inplace=False)
            elif isinstance(layer, nn.MaxPool2d):
                name = f'pool_{i}'
            elif isinstance(layer, nn.BatchNorm2d):
                name = f'bn_{i}'
            else:
                raise RuntimeError(f'Unrecognized layer: {layer.__class__.__name__}')
            
            model.add_module(name, layer)
            
            if name in self.content_layers:
                target = model(content_img).detach()
                content_loss = ContentLoss(target)
                model.add_module(f"content_loss_{i}", content_loss)
                content_losses.append(content_loss)
            
            if name in self.style_layers:
                target_feature = model(style_img).detach()
                target_gram = self.gram_matrix(target_feature)
                style_loss = StyleLoss(target_gram)
                model.add_module(f"style_loss_{i}", style_loss)
                style_losses.append(style_loss)
        
        return model, style_losses, content_losses
    
    def transfer(self, content_path, style_path, num_steps=300,
                 style_weight=100000, content_weight=1, optimizer='LBFGS'):
        """
        执行风格迁移
        
        Args:
            content_path: 内容图像路径
            style_path: 风格图像路径
            num_steps: 优化步数
            style_weight: 风格权重
            content_weight: 内容权重
            optimizer: 优化器类型 ('LBFGS' 或 'Adam')
        """
        print('开始风格迁移...')
        start_time = time.time()
        
        # 加载图像
        content_img = self.load_image(content_path)
        style_img = self.load_image(style_path)
        
        # 初始化生成图像
        input_img = content_img.clone()
        
        # VGG网络的归一化参数
        cnn_normalization_mean = torch.tensor([0.485, 0.456, 0.406]).to(self.device)
        cnn_normalization_std = torch.tensor([0.229, 0.224, 0.225]).to(self.device)
        
        # 构建模型和损失函数
        model, style_losses, content_losses = self.get_style_model_and_losses(
            self.cnn, cnn_normalization_mean, cnn_normalization_std, style_img, content_img)
        
        # 选择优化器
        optimizer_type = optimizer.lower()
        if optimizer_type == 'adam':
            optimizer = optim.Adam([input_img.requires_grad_()], lr=0.01)
            print('使用 Adam 优化器')
        else:
            optimizer = optim.LBFGS([input_img.requires_grad_()])
            print('使用 LBFGS 优化器')
        
        print(f'优化步数: {num_steps}')
        print(f'风格权重: {style_weight}, 内容权重: {content_weight}')
        print('-' * 50)
        
        # 优化循环
        run = [0]
        
        if optimizer_type == 'adam':
            # Adam优化器循环
            for step in range(num_steps):
                optimizer.zero_grad()
                input_img.data.clamp_(0, 1)
                
                model(input_img)
                
                style_score = 0
                content_score = 0
                
                for sl in style_losses:
                    style_score += sl.loss
                for cl in content_losses:
                    content_score += cl.loss
                
                style_score *= style_weight
                content_score *= content_weight
                
                loss = style_score + content_score
                loss.backward()
                optimizer.step()
                
                run[0] += 1
                if run[0] % 50 == 0:
                    print(f'步骤 {run[0]:3d}: 风格损失={style_score.item():6.2f} '
                          f'内容损失={content_score.item():6.2f} '
                          f'总损失={loss.item():6.2f}')
        else:
            # LBFGS优化器循环
            while run[0] <= num_steps:
                def closure():
                    optimizer.zero_grad()
                    input_img.data.clamp_(0, 1)
                    
                    model(input_img)
                    
                    style_score = 0
                    content_score = 0
                    
                    for sl in style_losses:
                        style_score += sl.loss
                    for cl in content_losses:
                        content_score += cl.loss
                    
                    style_score *= style_weight
                    content_score *= content_weight
                    
                    loss = style_score + content_score
                    
                    loss.backward()
                    
                    run[0] += 1
                    if run[0] % 50 == 0:
                        print(f'步骤 {run[0]:3d}: 风格损失={style_score.item():6.2f} '
                              f'内容损失={content_score.item():6.2f} '
                              f'总损失={loss.item():6.2f}')
                    
                    return loss
                
                optimizer.step(closure)
        
        input_img.data.clamp_(0, 1)
        
        elapsed_time = time.time() - start_time
        print(f'-' * 50)
        print(f'完成！用时: {elapsed_time:.1f}秒')
        
        return input_img
    
    def show_result(self, content_path, style_path, result_tensor):
        """显示结果对比"""
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 3, 1)
        content_img = Image.open(content_path)
        plt.imshow(content_img)
        plt.title('Content Image')
        plt.axis('off')
        
        plt.subplot(1, 3, 2)
        style_img = Image.open(style_path)
        plt.imshow(style_img)
        plt.title('Style Image')
        plt.axis('off')
        
        plt.subplot(1, 3, 3)
        result_img = self.unloader(result_tensor.cpu().clone().squeeze(0))
        plt.imshow(result_img)
        plt.title('Style Transfer Result')
        plt.axis('off')
        
        plt.tight_layout()
        plt.show()


# 辅助类
class ContentLoss(nn.Module):
    def __init__(self, target):
        super(ContentLoss, self).__init__()
        self.target = target.detach()
        self.loss_fn = nn.MSELoss()
        self.loss = 0
        
    def forward(self, input):
        self.loss = self.loss_fn(input, self.target)
        return input


class StyleLoss(nn.Module):
    def __init__(self, target_feature):
        super(StyleLoss, self).__init__()
        self.target = target_feature.detach()
        self.loss_fn = nn.MSELoss()
        self.loss = 0
        
    def forward(self, input):
        G = self.gram_matrix(input)
        self.loss = self.loss_fn(G, self.target)
        return input
    
    def gram_matrix(self, input):
        b, c, h, w = input.size()
        features = input.view(b * c, h * w)
        G = torch.mm(features, features.t())
        return G.div(b * c * h * w)


class Normalization(nn.Module):
    def __init__(self, mean, std):
        super(Normalization, self).__init__()
        self.mean = torch.tensor(mean, device=torch.device('cpu')).clone().detach().view(-1, 1, 1)
        self.std = torch.tensor(std, device=torch.device('cpu')).clone().detach().view(-1, 1, 1)
        
    def forward(self, img):
        return (img - self.mean.to(img.device)) / self.std.to(img.device)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    
    # 创建风格迁移实例
    style_transfer = StyleTransfer(device)
    
    # 图像路径
    content_path = 'content.jpg'
    style_path = 'style.jpg'
    output_path = 'output.jpg'
    
    # 检查文件是否存在
    import os
    if not os.path.exists(content_path):
        print(f'错误: 找不到内容图像 {content_path}')
        return
    
    if not os.path.exists(style_path):
        print(f'错误: 找不到风格图像 {style_path}')
        return
    
    # 执行风格迁移
    result = style_transfer.transfer(
        content_path=content_path,
        style_path=style_path,
        num_steps=1000,
        style_weight=100000,
        content_weight=1,
        optimizer='adam'  # 可选: 'LBFGS' 或 'Adam'
    )
    
    # 保存结果
    style_transfer.save_image(result, output_path)
    
    # 显示结果
    style_transfer.show_result(content_path, style_path, result)


if __name__ == '__main__':
    main()