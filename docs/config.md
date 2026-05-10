# `config.py` 文件說明

## 檔案用途 / File Purpose

**中文（繁體）**：集中管理 CycleGAN 的訓練參數、資料路徑、模型超參數與輸出目錄設定，方便統一調整與維護。

**English**: Centralizes CycleGAN training parameters, dataset paths, model hyperparameters, and output directory settings for easier maintenance.

## 重要項目 / Important Items

### `Config`
- **中文（繁體）**：配置類別，提供整個專案共用的設定值，例如資料集路徑、批次大小、影像尺寸、學習率、損失權重與裝置設定。
- **English**: Configuration class that provides shared settings across the project, such as dataset path, batch size, image size, learning rate, loss weights, and device settings.

### `config`
- **中文（繁體）**：`Config` 的全域實例，讓其他模組可以直接匯入並使用設定值。
- **English**: Global instance of `Config` so other modules can import and use the settings directly.

## 主要設定欄位 / Key Attributes

- `DATASET_PATH`：資料集根目錄 / Dataset root directory
- `BATCH_SIZE`：批次大小 / Batch size
- `IMAGE_SIZE`：影像尺寸 / Image size
- `NUM_WORKERS`：資料載入執行緒數 / Number of data loading workers
- `INPUT_CHANNELS`、`OUTPUT_CHANNELS`：輸入/輸出通道數 / Input and output channels
- `NUM_RESIDUAL_BLOCKS`：殘差塊數量 / Number of residual blocks
- `NUM_EPOCHS`：訓練輪數 / Number of training epochs
- `LEARNING_RATE`、`BETA1`、`BETA2`：優化器參數 / Optimizer parameters
- `LAMBDA_CYCLE`、`LAMBDA_IDENTITY`、`LAMBDA_GAN`：損失權重 / Loss weights
- `DEVICE`：運算裝置 / Compute device
- `CHECKPOINT_DIR`、`SAMPLE_DIR`：輸出目錄 / Output directories
- `POOL_SIZE`：假圖像緩衝區大小 / Fake image buffer size
- `VALIDATION_INTERVAL`、`SAVE_INTERVAL`：驗證與儲存間隔 / Validation and save intervals
