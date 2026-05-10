# `visualize.py` 文件說明

## 檔案用途 / File Purpose

**中文（繁體）**：負責將 CycleGAN 的訓練與推論結果視覺化，包括圖像對照與損失曲線。

**English**: Visualizes CycleGAN training and inference results, including image comparisons and loss curves.

## 重要函式 / Important Functions

### `denormalize(image_tensor)`
- **中文（繁體）**：將模型輸出的影像從 `[-1, 1]` 還原到 `[0, 1]`。
- **English**: Restores model output images from `[-1, 1]` back to `[0, 1]`.

### `tensor_to_image(tensor)`
- **中文（繁體）**：將 Tensor 轉成可供 matplotlib 顯示的 numpy 影像格式。
- **English**: Converts a tensor into a NumPy image format that can be displayed with matplotlib.

### `visualize_translation(real_A, fake_B, reconstructed_A, real_B, fake_A, reconstructed_B, save_path=None)`
- **中文（繁體）**：顯示 A→B→A 與 B→A→B 的轉換對照圖，可選擇儲存成檔案。
- **English**: Displays side-by-side A→B→A and B→A→B translation comparisons and can optionally save the figure.

### `plot_losses(losses_G, losses_D_A, losses_D_B, save_path=None)`
- **中文（繁體）**：繪製生成器與兩個判別器的損失曲線。
- **English**: Plots loss curves for the generator and both discriminators.

### `plot_comparison(original_images, translated_images, titles=None, save_path=None)`
- **中文（繁體）**：對照原圖與轉換後圖像，方便觀察轉換品質。
- **English**: Compares original images with translated images to inspect translation quality.
