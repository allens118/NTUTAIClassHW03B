# `main.py` 文件說明

## 檔案用途 / File Purpose

**中文（繁體）**：作為整個專案的主入口，串接資料載入、訓練與評估流程。

**English**: Serves as the main entry point of the project, connecting data loading, training, and evaluation.

## 重要函式 / Important Functions

### `main()`
- **中文（繁體）**：執行完整工作流程：設定隨機種子、建立必要目錄、載入資料、訓練模型，並在有 checkpoint 時進行評估與結果輸出。
- **English**: Runs the full workflow: sets the random seed, creates required directories, loads data, trains the model, and performs evaluation/output generation when a checkpoint exists.

## 主要流程 / Main Flow

1. 建立 `Config` 實例 / Create a `Config` instance
2. 設定隨機種子 / Set random seed
3. 建立必要目錄 / Create required directories
4. 載入訓練資料 / Load training data
5. 建立並訓練 `CycleGANTrainer` / Create and train `CycleGANTrainer`
6. 若 checkpoint 存在則執行 `CycleGANEvaluator` / If checkpoint exists, run `CycleGANEvaluator`
