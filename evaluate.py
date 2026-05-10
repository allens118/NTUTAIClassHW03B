# evaluate.py - 模型評估和圖像轉換
# 使用訓練好的模型進行推理

import os
import torch
from PIL import Image
from torchvision import transforms
import numpy as np
from tqdm import tqdm

from config import Config
from models import Generator

class CycleGANEvaluator:
    """
    CycleGAN 評估器
    功能: 使用訓練好的模型進行圖像轉換
    """
    def __init__(self, config, checkpoint_path):
        self.config = config
        self.device = torch.device(config.DEVICE)
        
        # ============ 創建生成器 ============
        self.G_A2B = Generator(config.INPUT_CHANNELS, 
                               config.OUTPUT_CHANNELS,
                               config.NUM_RESIDUAL_BLOCKS).to(self.device)
        
        self.G_B2A = Generator(config.INPUT_CHANNELS, 
                               config.OUTPUT_CHANNELS,
                               config.NUM_RESIDUAL_BLOCKS).to(self.device)
        
        # ============ 加載權重 ============
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.G_A2B.load_state_dict(checkpoint['G_A2B'])
        self.G_B2A.load_state_dict(checkpoint['G_B2A'])
        
        # 設置為評估模式
        self.G_A2B.eval()
        self.G_B2A.eval()
        
        # ============ 圖像預處理 ============
        self.transform = transforms.Compose([
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5],
                               std=[0.5, 0.5, 0.5])
        ])
        
        print(f"模型已加載: {checkpoint_path}")
    
    def translate_image(self, image_path, direction='A2B'):
        """
        轉換單個圖像
        
        參數:
        - image_path: 圖像文件路徑
        - direction: 'A2B' (馬->斑馬) 或 'B2A' (斑馬->馬)
        
        返回:
        - 轉換後的圖像 (PIL Image)
        """
        # 讀取圖像
        image = Image.open(image_path).convert('RGB')
        
        # 預處理
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # 選擇生成器
        if direction == 'A2B':
            generator = self.G_A2B
        else:
            generator = self.G_B2A
        
        # 推理
        with torch.no_grad():
            output_tensor = generator(image_tensor)
        
        # 反歸一化
        output_tensor = (output_tensor + 1) / 2  # [-1, 1] -> [0, 1]
        output_tensor = torch.clamp(output_tensor, 0, 1)
        
        # 轉換為 PIL Image
        output_image = transforms.ToPILImage()(output_tensor.squeeze(0).cpu())
        
        return output_image
    
    def translate_directory(self, input_dir, output_dir, direction='A2B'):
        """
        批量轉換目錄中的所有圖像
        
        參數:
        - input_dir: 輸入圖像目錄
        - output_dir: 輸出圖像目錄
        - direction: 轉換方向
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # 獲取所有圖像文件
        image_files = [f for f in os.listdir(input_dir) 
                      if f.endswith(('.jpg', '.png', '.jpeg'))]
        
        print(f"開始轉換 {len(image_files)} 張圖像...")
        
        for image_file in tqdm(image_files):
            input_path = os.path.join(input_dir, image_file)
            output_path = os.path.join(output_dir, image_file)
            
            # 轉換圖像
            output_image = self.translate_image(input_path, direction)
            
            # 保存結果
            output_image.save(output_path)
        
        print(f"轉換完成！結果已保存到: {output_dir}")


def main():
    """主評估函數"""
    config = Config()
    
    # 檢查點路徑
    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, 
                                   'checkpoint_epoch_200.pth')
    
    # 創建評估器
    evaluator = CycleGANEvaluator(config, checkpoint_path)
    
    # 轉換單個圖像
    output_image = evaluator.translate_image(
        './test_image.jpg', 
        direction='A2B'
    )
    output_image.save('./output_image.jpg')
    
    # 批量轉換
    evaluator.translate_directory(
        './test_images',
        './output_images',
        direction='A2B'
    )


if __name__ == '__main__':
    main()
