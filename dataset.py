# ============================================================================
# CycleGAN 數據集 (Dataset)
# 功能：加載和預處理馬/斑馬圖像
# ============================================================================

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np

# ============================================================================
# 1. 數據集類 (Dataset Class)
# ============================================================================

class Horse2ZebraDataset(Dataset):
    """
    Horse2Zebra 數據集類
    Horse2Zebra Dataset class
    
    功能 (Function):
    從文件夾加載馬或斑馬圖像，並應用預處理
    Load horse or zebra images from folders and apply preprocessing
    
    數據集結構 (Dataset structure):
    data/horse2zebra/
    ├── trainA/  (馬匹訓練圖像 - Horse training images)
    ├── trainB/  (斑馬訓練圖像 - Zebra training images)
    ├── testA/   (馬匹測試圖像 - Horse test images)
    └── testB/   (斑馬測試圖像 - Zebra test images)
    """
    
    def __init__(self, root_dir, domain='A', transform=None, mode='train'):
        """
        初始化數據集
        Initialize dataset
        
        參數 (Parameters):
        - root_dir: 數據集根目錄 (Dataset root directory)
        - domain: 'A' (馬匹) 或 'B' (斑馬) ('A' for horses or 'B' for zebras)
        - transform: 圖像預處理變換 (Image preprocessing transforms)
        - mode: 'train' 或 'test' ('train' or 'test')
        """
        self.root_dir = root_dir
        self.domain = domain
        self.transform = transform
        self.mode = mode
        
        # 構建圖像目錄路徑 (Construct image directory path)
        if mode == 'train':
            self.image_dir = os.path.join(root_dir, f'train{domain}')
        else:
            self.image_dir = os.path.join(root_dir, f'test{domain}')
        
        # 獲取所有圖像文件 (Get all image files)
        self.image_files = [
            f for f in os.listdir(self.image_dir)
            if f.endswith(('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'))
        ]
        
        print(f"Loaded {len(self.image_files)} images from {self.image_dir}")
    
    def __len__(self):
        """
        返回數據集大小
        Return dataset size
        """
        return len(self.image_files)
    
    def __getitem__(self, idx):
        """
        獲取單個樣本
        Get a single sample
        
        參數 (Parameters):
        - idx: 樣本索引 (Sample index)
        
        返回 (Returns):
        - image: 預處理後的圖像張量 (Preprocessed image tensor)
        """
        # 讀取圖像 (Read image)
        image_path = os.path.join(self.image_dir, self.image_files[idx])
        image = Image.open(image_path)
        
        # 轉換為 RGB (Convert to RGB)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # 應用預處理變換 (Apply preprocessing transforms)
        if self.transform:
            image = self.transform(image)
        
        return image


# ============================================================================
# 2. 數據加載函數 (Data Loading Functions)
# ============================================================================

def get_transforms(image_size=256):
    """
    獲取圖像預處理變換
    Get image preprocessing transforms
    
    預處理步驟 (Preprocessing steps):
    1. Resize 到 256×256
    2. 轉換為張量
    3. 歸一化到 [-1, 1]
    
    參數 (Parameters):
    - image_size: 目標圖像尺寸 (Target image size, default: 256)
    
    返回 (Returns):
    - transform: 預處理變換組合 (Preprocessing transform composition)
    """
    transform = transforms.Compose([
        # 調整圖像大小 (Resize image)
        transforms.Resize((image_size, image_size)),
        
        # 轉換為張量 (Convert to tensor)
        # 將像素值從 [0, 255] 轉換為 [0, 1]
        # Convert pixel values from [0, 255] to [0, 1]
        transforms.ToTensor(),
        
        # 歸一化 (Normalize)
        # 公式 (Formula): normalized = (x - 0.5) / 0.5
        # 結果範圍 (Result range): [-1, 1]
        transforms.Normalize(mean=[0.5, 0.5, 0.5], 
                            std=[0.5, 0.5, 0.5])
    ])
    
    return transform


def get_data_loaders(dataset_path, batch_size=4, image_size=256, 
                     num_workers=4, shuffle=True):
    """
    創建訓練數據加載器
    Create training data loaders
    
    參數 (Parameters):
    - dataset_path: 數據集路徑 (Dataset path)
    - batch_size: 批次大小 (Batch size, default: 4)
    - image_size: 圖像尺寸 (Image size, default: 256)
    - num_workers: 數據加載線程數 (Number of data loading threads, default: 4)
    - shuffle: 是否打亂數據 (Whether to shuffle data, default: True)
    
    返回 (Returns):
    - loader_A: 馬匹數據加載器 (Horse data loader)
    - loader_B: 斑馬數據加載器 (Zebra data loader)
    """
    # 獲取預處理變換 (Get preprocessing transforms)
    transform = get_transforms(image_size)
    
    # 創建數據集 (Create datasets)
    dataset_A = Horse2ZebraDataset(
        root_dir=dataset_path,
        domain='A',
        transform=transform,
        mode='train'
    )
    
    dataset_B = Horse2ZebraDataset(
        root_dir=dataset_path,
        domain='B',
        transform=transform,
        mode='train'
    )
    
    # 創建數據加載器 (Create data loaders)
    loader_A = DataLoader(
        dataset_A,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=True
    )
    
    loader_B = DataLoader(
        dataset_B,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=True
    )
    
    return loader_A, loader_B


def get_test_loader(dataset_path, domain='A', batch_size=1, 
                    image_size=256, num_workers=0):
    """
    創建測試數據加載器
    Create test data loader
    
    參數 (Parameters):
    - dataset_path: 數據集路徑 (Dataset path)
    - domain: 'A' (馬匹) 或 'B' (斑馬) ('A' for horses or 'B' for zebras)
    - batch_size: 批次大小 (Batch size, default: 1)
    - image_size: 圖像尺寸 (Image size, default: 256)
    - num_workers: 數據加載線程數 (Number of data loading threads, default: 0)
    
    返回 (Returns):
    - loader: 測試數據加載器 (Test data loader)
    """
    # 獲取預處理變換 (Get preprocessing transforms)
    transform = get_transforms(image_size)
    
    # 創建數據集 (Create dataset)
    dataset = Horse2ZebraDataset(
        root_dir=dataset_path,
        domain=domain,
        transform=transform,
        mode='test'
    )
    
    # 創建數據加載器 (Create data loader)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    
    return loader
