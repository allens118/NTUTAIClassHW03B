# utils.py - 工具函數和輔助類
# 包含圖像緩衝區、檢查點保存等

import torch
import numpy as np
import random
import os

class ImageBuffer:
    """
    圖像緩衝區
    功能: 防止判別器過度擬合
    原理: 保存最近生成的 N 張假圖像，訓練判別器時隨機選擇
    """
    def __init__(self, buffer_size=50):
        self.buffer_size = buffer_size
        self.buffer = []
    
    def query(self, images):
        """
        查詢緩衝區
        
        參數:
        - images: 新生成的圖像 (batch_size, channels, height, width)
        
        返回:
        - 從緩衝區中選擇的圖像
        """
        if self.buffer_size == 0:
            return images
        
        return_images = []
        
        for image in images:
            # 將圖像轉換為 CPU 並分離梯度
            image = image.detach().cpu()
            
            if len(self.buffer) < self.buffer_size:
                # 緩衝區未滿，直接添加
                self.buffer.append(image)
                return_images.append(image)
            else:
                # 緩衝區已滿，隨機替換
                if random.uniform(0, 1) > 0.5:
                    # 50% 概率返回緩衝區中的舊圖像
                    idx = random.randint(0, self.buffer_size - 1)
                    temp = self.buffer[idx].clone()
                    self.buffer[idx] = image
                    return_images.append(temp)
                else:
                    # 50% 概率返回新圖像
                    return_images.append(image)
        
        # 轉換回 GPU
        return_images = torch.stack(return_images).to(images.device)
        return return_images


def save_checkpoint(model, optimizer, epoch, path):
    """
    保存模型檢查點
    
    參數:
    - model: 模型
    - optimizer: 優化器
    - epoch: 當前 epoch
    - path: 保存路徑
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }
    
    torch.save(checkpoint, path)
    print(f"檢查點已保存: {path}")


def load_checkpoint(model, optimizer, path):
    """
    加載模型檢查點
    
    參數:
    - model: 模型
    - optimizer: 優化器
    - path: 檢查點路徑
    
    返回:
    - epoch: 恢復的 epoch 數
    """
    checkpoint = torch.load(path)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    
    print(f"檢查點已加載: {path}")
    return epoch


def set_seed(seed):
    """
    設置隨機種子
    確保實驗可重現性
    
    參數:
    - seed: 隨機種子
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    
    # 確保卷積層使用確定性算法
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print(f"隨機種子已設置: {seed}")


def create_directories(config):
    """
    創建必要的目錄
    
    參數:
    - config: 配置對象
    """
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.SAMPLE_DIR, exist_ok=True)
    print("目錄已創建")
