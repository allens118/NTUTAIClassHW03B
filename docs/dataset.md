# `dataset.py` 文件說明

## 檔案用途 / File Purpose

**中文（繁體）**：負責載入 Horse2Zebra 圖像資料，並提供訓練與測試所需的前處理、Dataset 與 DataLoader。

**English**: Loads the Horse2Zebra image dataset and provides preprocessing, Dataset, and DataLoader utilities for training and testing.

## 重要類別與函式 / Important Classes and Functions

### `Horse2ZebraDataset`
- **中文（繁體）**：自訂資料集類別，從 `trainA/trainB/testA/testB` 讀取影像，並在需要時轉為 RGB、套用影像轉換。
- **English**: Custom dataset class that reads images from `trainA/trainB/testA/testB`, converts them to RGB when needed, and applies transforms.

#### `__init__(root_dir, domain='A', transform=None, mode='train')`
- **中文（繁體）**：初始化資料集，決定要讀取馬匹域 `A` 或斑馬域 `B`，以及訓練或測試資料夾。
- **English**: Initializes the dataset, selecting horse domain `A` or zebra domain `B`, and choosing the training or test folder.

#### `__len__()`
- **中文（繁體）**：回傳資料集中的影像數量。
- **English**: Returns the number of images in the dataset.

#### `__getitem__(idx)`
- **中文（繁體）**：讀取指定索引的影像，轉成 RGB，並套用預處理後回傳張量。
- **English**: Loads the image at the given index, converts it to RGB, applies preprocessing, and returns a tensor.

### `get_transforms(image_size=256)`
- **中文（繁體）**：建立影像前處理流程，包括 Resize、ToTensor 與 Normalize，將像素值標準化到 `[-1, 1]`。
- **English**: Builds the preprocessing pipeline with Resize, ToTensor, and Normalize, mapping pixel values to `[-1, 1]`.

### `get_data_loaders(dataset_path, batch_size=4, image_size=256, num_workers=4, shuffle=True)`
- **中文（繁體）**：建立訓練用的兩個 DataLoader，分別對應馬匹與斑馬資料。
- **English**: Creates two training DataLoaders, one for horse images and one for zebra images.

### `get_test_loader(dataset_path, domain='A', batch_size=1, image_size=256, num_workers=0)`
- **中文（繁體）**：建立測試用 DataLoader，適用於單一域的推論或驗證。
- **English**: Creates a test DataLoader for inference or evaluation on a single domain.
