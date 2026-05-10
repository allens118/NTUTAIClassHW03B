# `train.py` 文件說明

## 檔案用途 / File Purpose

**中文（繁體）**：負責 CycleGAN 的完整訓練流程，包含損失計算、反向傳播、權重更新、checkpoint 儲存與訓練紀錄。

**English**: Handles the full CycleGAN training workflow, including loss computation, backpropagation, weight updates, checkpoint saving, and training logs.

## 重要類別與函式 / Important Classes and Functions

### `CycleGANLoss`
- **中文（繁體）**：集中管理 CycleGAN 訓練中使用的損失函式。
- **English**: Collects the loss functions used during CycleGAN training.

#### `gan_loss(discriminator_output, is_real)`
- **中文（繁體）**：計算對抗損失，用於訓練生成器或判別器判斷真假影像。
- **English**: Computes the adversarial loss used to train the generator or discriminator on real/fake classification.

#### `cycle_loss(real_image, reconstructed_image, lambda_cycle=10.0)`
- **中文（繁體）**：計算循環一致性損失，讓 A→B→A 或 B→A→B 後能接近原圖。
- **English**: Computes cycle-consistency loss so A→B→A or B→A→B stays close to the original image.

#### `identity_loss(real_image, identity_image, lambda_identity=5.0)`
- **中文（繁體）**：計算恆等損失，避免目標域圖像被不必要地改變。
- **English**: Computes identity loss to prevent unnecessary changes to images already in the target domain.

### `CycleGANTrainer`
- **中文（繁體）**：訓練器主類別，管理模型、優化器、圖像緩衝區、訓練步驟與 checkpoint。
- **English**: Main trainer class that manages models, optimizers, image buffers, training steps, and checkpoints.

#### `__init__(config)`
- **中文（繁體）**：初始化訓練環境，建立模型、優化器、緩衝區與輸出目錄。
- **English**: Initializes the training environment by creating models, optimizers, buffers, and output directories.

#### `train_epoch(loader_A, loader_B, epoch)`
- **中文（繁體）**：執行一個 epoch 的完整訓練流程，包括生成器與兩個判別器更新。
- **English**: Runs a full training epoch, including updates for the generator and both discriminators.

#### `save_checkpoint(epoch)`
- **中文（繁體）**：儲存目前模型、優化器與損失紀錄，方便之後恢復訓練。
- **English**: Saves the current models, optimizers, and loss history so training can be resumed later.

#### `load_checkpoint(checkpoint_path)`
- **中文（繁體）**：讀取 checkpoint 並恢復模型、優化器與訓練狀態。
- **English**: Loads a checkpoint and restores model, optimizer, and training state.

### `main()`
- **中文（繁體）**：訓練入口函式，負責設定種子、載入資料、執行訓練迴圈與儲存最終模型。
- **English**: Training entry function responsible for setting the seed, loading data, running the training loop, and saving the final model.
