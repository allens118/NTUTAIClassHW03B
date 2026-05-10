# `evaluate.py` 文件說明

## 檔案用途 / File Purpose

**中文（繁體）**：使用訓練完成的 CycleGAN 權重進行圖像轉換推論，並支援單張與批次資料夾轉換。

**English**: Performs image translation inference using trained CycleGAN weights and supports both single-image and batch-folder translation.

## 重要類別與函式 / Important Classes and Functions

### `CycleGANEvaluator`
- **中文（繁體）**：評估器類別，負責載入模型權重、建立推論流程、以及執行馬轉斑馬或斑馬轉馬。
- **English**: Evaluator class responsible for loading model weights, setting up inference, and translating horse-to-zebra or zebra-to-horse.

#### `__init__(config, checkpoint_path)`
- **中文（繁體）**：初始化評估器，建立兩個生成器並載入 checkpoint 權重，設定為評估模式。
- **English**: Initializes the evaluator, creates two generators, loads checkpoint weights, and switches them to evaluation mode.

#### `translate_image(image_path, direction='A2B')`
- **中文（繁體）**：轉換單張圖片，支援 `A2B` 或 `B2A` 方向，並回傳 PIL 圖像。
- **English**: Translates a single image in either `A2B` or `B2A` direction and returns a PIL image.

#### `translate_directory(input_dir, output_dir, direction='A2B')`
- **中文（繁體）**：批次轉換資料夾內所有影像，並將結果儲存到指定輸出資料夾。
- **English**: Translates all images in a directory and saves the results to the specified output folder.

### `main()`
- **中文（繁體）**：範例執行入口，示範如何載入 checkpoint 並進行單張與批次推論。
- **English**: Example entry point showing how to load a checkpoint and run single-image and batch inference.
