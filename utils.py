import torch
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

def gram_matrix(x):
    """Computes the Gram matrix for style loss.

    Args:
        x: Input tensor of shape (batch, channels, height, width)

    Returns:
        Gram matrix of shape (batch*channels, batch*channels)
        normalized by batch*channels*height*width
    """
    b, c, h, w = x.size()
    features = x.view(b * c, h * w)
    G = torch.mm(features, features.t())
    return G.div(b * c * h * w)


def load_image(image_path, max_size=512):
    """加载并预处理图像"""
    image = Image.open(image_path).convert('RGB')
    
    # 保持宽高比的缩放
    size = max_size
    if image.size[0] > image.size[1]:
        size = int(image.size[1] * max_size / image.size[0])
        image = image.resize((max_size, size), Image.LANCZOS)
    else:
        size = int(image.size[0] * max_size / image.size[1])
        image = image.resize((size, max_size), Image.LANCZOS)
    
    # 转换为tensor
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    image = transform(image).unsqueeze(0)
    return image

def tensor_to_image(tensor):
    """将tensor转换回PIL图像"""
    tensor = tensor.cpu().clone().squeeze(0)
    
    # 反归一化
    tensor = tensor * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    tensor = tensor + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    tensor = torch.clamp(tensor, 0, 1)
    
    # 转换为PIL图像
    transform = transforms.ToPILImage()
    return transform(tensor)

def save_image(tensor, path):
    """保存图像"""
    image = tensor_to_image(tensor)
    image.save(path)
    print(f'图像已保存到: {path}')

def show_images(content_path, style_path, result_tensor, save_path=None):
    """显示内容图像、风格图像和结果"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 加载原始图像
    content_img = Image.open(content_path)
    style_img = Image.open(style_path)
    result_img = tensor_to_image(result_tensor)
    
    # 显示图像
    axes[0].imshow(content_img)
    axes[0].set_title('内容图像')
    axes[0].axis('off')
    
    axes[1].imshow(style_img)
    axes[1].set_title('风格图像')
    axes[1].axis('off')
    
    axes[2].imshow(result_img)
    axes[2].set_title('风格迁移结果')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'对比图已保存到: {save_path}')
    
    plt.show()

def print_system_info():
    """打印系统信息"""
    print('系统信息:')
    print(f'PyTorch版本: {torch.__version__}')
    print(f'CUDA可用: {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'CUDA版本: {torch.version.cuda}')
        print(f'GPU数量: {torch.cuda.device_count()}')
        print(f'当前GPU: {torch.cuda.get_device_name()}')
    print()

def batch_style_transfer(content_paths, style_path, output_dir, **kwargs):
    """批量风格迁移"""
    import os
    from style_transfer import StyleTransfer
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    style_transfer = StyleTransfer(device)
    
    for content_path in content_paths:
        print(f'处理: {content_path}')
        
        # 生成输出文件名
        content_name = os.path.splitext(os.path.basename(content_path))[0]
        output_path = os.path.join(output_dir, f'{content_name}_styled.jpg')
        
        # 执行风格迁移
        result = style_transfer.transfer(content_path, style_path, **kwargs)
        
        # 保存结果
        style_transfer.save_result(result, output_path)
        
        print(f'完成: {output_path}')
    
    print(f'批量处理完成！结果保存在: {output_dir}')