import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import time
from utils import gram_matrix
from style_transfer_model import VGGNet, VGG_LAYERS

class StyleTransferOptimized:
    """优化版风格迁移"""
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.cnn = VGGNet().to(device).eval()

        # 图像预处理
        self.transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor()
        ])
    
    def load_image(self, path):
        """加载图像"""
        image = Image.open(path).convert('RGB')
        return self.transform(image).unsqueeze(0).to(self.device)
    
    def save_image(self, tensor, path):
        """保存图像"""
        image = tensor.cpu().clone().squeeze(0)
        transforms.ToPILImage()(image).save(path)
        print(f'已保存: {path}')

    def transfer(self, content_path, style_path, steps=300, style_weight=1e5, content_weight=1,
                 log_dir=None):
        """执行风格迁移

        Args:
            log_dir: TensorBoard 日志目录（可选）
        """
        if log_dir:
            try:
                from torch.utils.tensorboard import SummaryWriter
                writer = SummaryWriter(log_dir=log_dir)
            except ImportError:
                print("Warning: tensorboard not installed, skipping logging")
                log_dir = None

        print(f'开始风格迁移 - 设备: {self.device}')
        start_time = time.time()
        
        # 加载图像
        content = self.load_image(content_path)
        style = self.load_image(style_path)
        target = content.clone().requires_grad_(True)
        
        # VGG归一化
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        
        # 提取特征函数
        def get_features(x):
            x = normalize(x)
            return self.cnn(x)
        
        # 计算目标特征
        content_features = get_features(content)
        style_features = get_features(style)
        style_grams = [gram_matrix(f) for f in style_features]
        
        # 优化器
        optimizer = optim.LBFGS([target])
        
        # 优化循环
        step = [0]
        while step[0] <= steps:
            def closure():
                optimizer.zero_grad()
                target.data.clamp_(0, 1)
                
                # 计算损失
                target_features = get_features(target)
                
                # 内容损失 (conv4_1)
                content_loss = nn.functional.mse_loss(target_features[3], content_features[3])
                
                # 风格损失
                style_loss = 0
                for i in range(5):
                    target_gram = gram_matrix(target_features[i])
                    style_loss += nn.functional.mse_loss(target_gram, style_grams[i]) / 4 ** i
                
                total_loss = content_weight * content_loss + style_weight * style_loss
                total_loss.backward()
                
                step[0] += 1
                if step[0] % 50 == 0:
                    print(f'步骤 {step[0]:3d}: 内容损失={content_loss.item():6.2f} '
                          f'风格损失={style_loss.item():6.2f} '
                          f'总损失={total_loss.item():6.2f}')
                    if log_dir:
                        writer.add_scalar('loss/total', total_loss.item(), step[0])
                        writer.add_scalar('loss/content', content_loss.item(), step[0])
                        writer.add_scalar('loss/style', style_loss.item(), step[0])

                return total_loss
            
            optimizer.step(closure)
        
        target.data.clamp_(0, 1)
        print(f'完成! 用时: {time.time() - start_time:.1f}秒')
        return target
    
    def show_result(self, content_path, style_path, result):
        """显示结果"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        images = [
            (Image.open(content_path), 'Content'),
            (Image.open(style_path), 'Style'),
            (transforms.ToPILImage()(result.cpu().squeeze(0)), 'Result')
        ]
        
        for ax, (img, title) in zip(axes, images):
            ax.imshow(img)
            ax.set_title(title)
            ax.axis('off')
        
        plt.tight_layout()
        plt.show()


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    
    st = StyleTransferOptimized(device)
    
    try:
        result = st.transfer(
            'content.jpg',
            'style.jpg', 
            steps=300,
            style_weight=1e5,
            content_weight=1
        )
        
        st.save_image(result, 'output_optimized.jpg')
        st.show_result('content.jpg', 'style.jpg', result)
        
    except FileNotFoundError:
        print('错误: 请确保 content.jpg 和 style.jpg 文件存在')

if __name__ == '__main__':
    main()