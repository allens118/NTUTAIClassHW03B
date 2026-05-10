# `utils.py` 文件說明

## 檔案用途 / File Purpose

**中文（繁體）**：提供 CycleGAN 訓練與推論過程中的輔助工具，例如假圖像緩衝區、checkpoint 保存/載入、隨機種子與目錄建立。

**English**: Provides helper utilities for CycleGAN training and inference, including the fake image buffer, checkpoint save/load, random seed setup, and directory creation.

## 重要類別與函式 / Important Classes and Functions

### `ImageBuffer`
- **中文（繁體）**：假圖像緩衝區，讓判別器訓練時混入舊的生成影像，降低震盪並提升穩定性。
- **English**: Fake image buffer that mixes older generated images into discriminator training to reduce oscillation and improve stability.

#### `__init__(buffer_size=50)`
- **中文（繁體）**：設定緩衝區大小。
- **English**: Sets the buffer size.

#### `query(images)`
- **中文（繁體）**：將新生成的假圖像送入緩衝區，並以機率回傳舊圖或新圖。
- **English**: Inserts newly generated fake images into the buffer and probabilistically returns either old or new images.

### `save_checkpoint(model, optimizer, epoch, path)`
- **中文（繁體）**：儲存單一模型與優化器的 checkpoint。
- **English**: Saves a checkpoint for a single model and optimizer.

### `load_checkpoint(model, optimizer, path)`
- **中文（繁體）**：載入單一模型與優化器的 checkpoint，並回傳 epoch。
- **English**: Loads a checkpoint for a single model and optimizer and returns the epoch.

### `set_seed(seed)`
- **中文（繁體）**：設定亂數種子，提升實驗可重現性。
- **English**: Sets the random seed to improve experiment reproducibility.

### `create_directories(config)`
- **中文（繁體）**：建立訓練需要的目錄，例如 checkpoint 與 sample 目錄。
- **English**: Creates the directories required for training, such as checkpoint and sample folders.
