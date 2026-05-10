# visualize.py - 訓練結果可視化
# 繪製轉換結果和損失曲線

import torch
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms
import os

def denormalize(image_tensor):
    """
    反歸一化圖像
    將 [-1, 1] 轉換為 [0, 1]
    """
    image_tensor = (image_tensor + 1) / 2
    image_tensor = torch.clamp(image_tensor, 0, 1)
    return image_tensor


def tensor_to_image(tensor):
    """
    將張量轉換為 numpy 圖像
    """
    image = denormalize(tensor).detach().cpu()
    image = image.permute(1, 2, 0).numpy()
    return image


def visualize_translation(real_A, fake_B, reconstructed_A, 
                         real_B, fake_A, reconstructed_B,
                         save_path=None):
    """
    並排顯示轉換結果
    
    參數:
    - real_A: 真實馬匹圖像
    - fake_B: 生成的斑馬圖像
    - reconstructed_A: 重建的馬匹圖像
    - real_B: 真實斑馬圖像
    - fake_A: 生成的馬匹圖像
    - reconstructed_B: 重建的斑馬圖像
    - save_path: 保存路徑 (可選)
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 上排: A -> B -> A
    axes[0, 0].imshow(tensor_to_image(real_A[0]))
    axes[0, 0].set_title('Real Horse')
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(tensor_to_image(fake_B[0]))
    axes[0, 1].set_title('Generated Zebra')
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(tensor_to_image(reconstructed_A[0]))
    axes[0, 2].set_title('Reconstructed Horse')
    axes[0, 2].axis('off')
    
    # 下排: B -> A -> B
    axes[1, 0].imshow(tensor_to_image(real_B[0]))
    axes[1, 0].set_title('Real Zebra')
    axes[1, 0].axis('off')
    
    axes[1, 1].imshow(tensor_to_image(fake_A[0]))
    axes[1, 1].set_title('Generated Horse')
    axes[1, 1].axis('off')
    
    axes[1, 2].imshow(tensor_to_image(reconstructed_B[0]))
    axes[1, 2].set_title('Reconstructed Zebra')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"圖像已保存: {save_path}")
    
    plt.show()


def plot_losses(losses_G, losses_D_A, losses_D_B, save_path=None):
    """
    繪製訓練損失曲線
    
    參數:
    - losses_G: 生成器損失列表
    - losses_D_A: 判別器 A 損失列表
    - losses_D_B: 判別器 B 損失列表
    - save_path: 保存路徑 (可選)
    """
    plt.figure(figsize=(12, 6))
    
    epochs = range(1, len(losses_G) + 1)
    
    plt.plot(epochs, losses_G, label='Generator Loss', linewidth=2)
    plt.plot(epochs, losses_D_A, label='Discriminator A Loss', linewidth=2)
    plt.plot(epochs, losses_D_B, label='Discriminator B Loss', linewidth=2)
    
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title('CycleGAN Training Losses', fontsize=14)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"圖表已保存: {save_path}")
    
    plt.show()


def plot_comparison(original_images, translated_images, 
                   titles=None, save_path=None):
    """
    繪製原始圖像和轉換圖像的對比
    
    參數:
    - original_images: 原始圖像列表
    - translated_images: 轉換後的圖像列表
    - titles: 標題列表 (可選)
    - save_path: 保存路徑 (可選)
    """
    num_images = len(original_images)
    fig, axes = plt.subplots(2, num_images, figsize=(15, 6))
    
    for i in range(num_images):
        # 原始圖像
        axes[0, i].imshow(tensor_to_image(original_images[i]))
        axes[0, i].set_title(f'Original {i+1}')
        axes[0, i].axis('off')
        
        # 轉換圖像
        axes[1, i].imshow(tensor_to_image(translated_images[i]))
        axes[1, i].set_title(f'Translated {i+1}')
        axes[1, i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"對比圖已保存: {save_path}")
    
    plt.show()
