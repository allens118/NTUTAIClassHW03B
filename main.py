# main.py - 主程序入口
# 整合訓練、評估和可視化

import os
import torch
from config import Config
from train import CycleGANTrainer
from dataset import get_data_loaders
from evaluate import CycleGANEvaluator
from utils import set_seed, create_directories

def main():
    """主程序"""
    
    # ============ 配置 ============
    config = Config()
    
    # 設置隨機種子
    set_seed(42)
    
    # 創建必要的目錄
    create_directories(config)
    
    # ============ 加載數據 ============
    print("加載數據...")
    train_loader_A, train_loader_B, test_loader_A, test_loader_B = get_data_loaders(
        config.DATASET_PATH,
        batch_size=config.BATCH_SIZE,
        image_size=config.IMAGE_SIZE,
        num_workers=config.NUM_WORKERS
    )
    
    # ============ 訓練 ============
    print("開始訓練...")
    trainer = CycleGANTrainer(config)
    trainer.train(train_loader_A, train_loader_B)
    
    # ============ 評估 ============
    print("開始評估...")
    checkpoint_path = os.path.join(config.CHECKPOINT_DIR, 
                                   'checkpoint_epoch_200.pth')
    
    if os.path.exists(checkpoint_path):
        evaluator = CycleGANEvaluator(config, checkpoint_path)
        
        # 轉換測試圖像
        evaluator.translate_directory(
            config.TEST_DIR_A,
            os.path.join(config.SAMPLE_DIR, 'A2B'),
            direction='A2B'
        )
        
        evaluator.translate_directory(
            config.TEST_DIR_B,
            os.path.join(config.SAMPLE_DIR, 'B2A'),
            direction='B2A'
        )
    else:
        print(f"檢查點不存在: {checkpoint_path}")


if __name__ == '__main__':
    main()
