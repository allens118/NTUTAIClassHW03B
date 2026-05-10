# ============================================================================
# CycleGAN 配置文件 (Configuration File)
# 功能：集中管理所有訓練參數和模型配置
# ============================================================================

class Config:
    """
    CycleGAN 配置類
    Configuration class for CycleGAN training and inference
    """
    
    # ========== 數據集配置 (Dataset Configuration) ==========
    DATASET_PATH = './data/horse2zebra'      # 數據集路徑 (Dataset path)
    BATCH_SIZE = 4                           # 批次大小 (Batch size)
    IMAGE_SIZE = 256                         # 圖像尺寸 (Image size: 256x256)
    NUM_WORKERS = 4                          # 數據加載線程數 (Number of data loading threads)
    
    # ========== 模型配置 (Model Configuration) ==========
    INPUT_CHANNELS = 3                       # 輸入通道數 (Input channels: RGB)
    OUTPUT_CHANNELS = 3                      # 輸出通道數 (Output channels: RGB)
    NUM_RESIDUAL_BLOCKS = 9                  # 殘差塊數量 (Number of residual blocks)
    
    # ========== 訓練配置 (Training Configuration) ==========
    NUM_EPOCHS = 200                         # 訓練輪數 (Number of training epochs)
    LEARNING_RATE = 0.0002                   # 學習率 (Learning rate)
    BETA1 = 0.5                              # Adam 優化器 beta1 參數
    BETA2 = 0.999                            # Adam 優化器 beta2 參數
    
    # ========== 損失函數權重 (Loss Weights) ==========
    LAMBDA_CYCLE = 10.0                      # 循環損失權重 (Cycle loss weight)
    LAMBDA_IDENTITY = 5.0                    # 恆等損失權重 (Identity loss weight)
    LAMBDA_GAN = 1.0                         # GAN 損失權重 (GAN loss weight)
    
    # ========== 訓練設置 (Training Settings) ==========
    DEVICE = 'cuda'                          # 設備 (Device: 'cuda' or 'cpu')
    CHECKPOINT_DIR = './checkpoints'         # 檢查點保存目錄 (Checkpoint directory)
    SAMPLE_DIR = './samples'                 # 樣本保存目錄 (Sample directory)
    POOL_SIZE = 50                           # 圖像緩衝區大小 (Image buffer pool size)
    
    # ========== 驗證設置 (Validation Settings) ==========
    VALIDATION_INTERVAL = 10                 # 驗證間隔 (Validation interval in epochs)
    SAVE_INTERVAL = 10                       # 保存間隔 (Save interval in epochs)

# 創建全局配置實例 (Create global config instance)
config = Config()
