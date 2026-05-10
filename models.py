# ============================================================================
# CycleGAN 模型定義 (Model Definition)
# 功能：定義生成器、判別器和其他神經網絡層
# ============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# 1. 殘差塊 (Residual Block)
# ============================================================================

class ResidualBlock(nn.Module):
    """
    殘差塊 - 允許梯度直接流動
    Residual Block - Enables direct gradient flow
    
    結構 (Structure):
    Input → Conv(3x3) → InstanceNorm → ReLU → Conv(3x3) → InstanceNorm → + Input → Output
    """
    
    def __init__(self, in_channels):
        """
        初始化殘差塊
        Initialize residual block
        
        參數 (Parameters):
        - in_channels: 輸入通道數 (Input channels)
        """
        super(ResidualBlock, self).__init__()
        
        # 第一個卷積層 (First convolution layer)
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, 
                               padding=1, padding_mode='reflect')
        self.norm1 = nn.InstanceNorm2d(in_channels)
        
        # 第二個卷積層 (Second convolution layer)
        self.conv2 = nn.Conv2d(in_channels, in_channels, kernel_size=3, 
                               padding=1, padding_mode='reflect')
        self.norm2 = nn.InstanceNorm2d(in_channels)
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        """
        前向傳播
        Forward pass
        
        公式 (Formula): output = x + conv_block(x)
        """
        residual = x
        
        # 第一個卷積塊 (First conv block)
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.relu(out)
        
        # 第二個卷積塊 (Second conv block)
        out = self.conv2(out)
        out = self.norm2(out)
        
        # 跳過連接 (Skip connection)
        out = out + residual
        
        return out


# ============================================================================
# 2. 生成器 (Generator)
# ============================================================================

class Generator(nn.Module):
    """
    CycleGAN 生成器 - 將圖像從一個域轉換到另一個域
    CycleGAN Generator - Translates images from one domain to another
    
    架構 (Architecture):
    Input (3×256×256)
        ↓
    Initial Layer: 7×7 Conv (64 channels)
        ↓
    Encoder: 2 個下採樣層 (2 downsampling layers)
        ↓
    Residual Blocks: 9 個殘差塊 (9 residual blocks)
        ↓
    Decoder: 2 個上採樣層 (2 upsampling layers)
        ↓
    Output Layer: 7×7 Conv + Tanh
        ↓
    Output (3×256×256)
    """
    
    def __init__(self, input_channels=3, output_channels=3, num_residual_blocks=9):
        """
        初始化生成器
        Initialize generator
        
        參數 (Parameters):
        - input_channels: 輸入通道數 (Input channels, default: 3 for RGB)
        - output_channels: 輸出通道數 (Output channels, default: 3 for RGB)
        - num_residual_blocks: 殘差塊數量 (Number of residual blocks, default: 9)
        """
        super(Generator, self).__init__()
        
        # ===== 初始層 (Initial Layer) =====
        # 7×7 卷積層，將 3 通道轉換為 64 通道
        # 7×7 convolution layer, converts 3 channels to 64 channels
        self.initial = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=7, padding=3, 
                     padding_mode='reflect'),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        # ===== 編碼器 (Encoder) - 下採樣 =====
        # 2 個下採樣層，將特徵圖尺寸從 256×256 → 128×128 → 64×64
        # 2 downsampling layers, reduce feature map size
        self.encoder = nn.ModuleList()
        
        # 第一個下採樣層 (First downsampling)
        self.encoder.append(nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.ReLU(inplace=True)
        ))
        
        # 第二個下採樣層 (Second downsampling)
        self.encoder.append(nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.ReLU(inplace=True)
        ))
        
        # ===== 殘差塊 (Residual Blocks) =====
        # 9 個殘差塊，保持特徵圖尺寸不變
        # 9 residual blocks, maintain feature map size
        self.residual_blocks = nn.ModuleList([
            ResidualBlock(256) for _ in range(num_residual_blocks)
        ])
        
        # ===== 解碼器 (Decoder) - 上採樣 =====
        # 2 個上採樣層，將特徵圖尺寸從 64×64 → 128×128 → 256×256
        # 2 upsampling layers, increase feature map size
        self.decoder = nn.ModuleList()
        
        # 第一個上採樣層 (First upsampling)
        self.decoder.append(nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, 
                              padding=1, output_padding=1),
            nn.InstanceNorm2d(128),
            nn.ReLU(inplace=True)
        ))
        
        # 第二個上採樣層 (Second upsampling)
        self.decoder.append(nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, 
                              padding=1, output_padding=1),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True)
        ))
        
        # ===== 輸出層 (Output Layer) =====
        # 7×7 卷積層，將 64 通道轉換回 3 通道
        # 7×7 convolution layer, converts 64 channels back to 3 channels
        self.output = nn.Sequential(
            nn.Conv2d(64, output_channels, kernel_size=7, padding=3, 
                     padding_mode='reflect'),
            nn.Tanh()  # 輸出範圍 [-1, 1] (Output range: [-1, 1])
        )
    
    def forward(self, x):
        """
        前向傳播
        Forward pass
        
        參數 (Parameters):
        - x: 輸入圖像張量 (Input image tensor), shape: (batch_size, 3, 256, 256)
        
        返回 (Returns):
        - 輸出圖像張量 (Output image tensor), shape: (batch_size, 3, 256, 256)
        """
        # 初始層 (Initial layer)
        x = self.initial(x)
        
        # 編碼器 (Encoder)
        for layer in self.encoder:
            x = layer(x)
        
        # 殘差塊 (Residual blocks)
        for block in self.residual_blocks:
            x = block(x)
        
        # 解碼器 (Decoder)
        for layer in self.decoder:
            x = layer(x)
        
        # 輸出層 (Output layer)
        x = self.output(x)
        
        return x


# ============================================================================
# 3. 判別器 (Discriminator)
# ============================================================================

class Discriminator(nn.Module):
    """
    CycleGAN 判別器 - PatchGAN 架構
    CycleGAN Discriminator - PatchGAN architecture
    
    功能 (Function):
    判斷圖像的每個 patch 是真實還是生成的
    Determines whether each patch of an image is real or generated
    
    架構 (Architecture):
    Input (3×256×256)
        ↓
    Conv (64×128×128) + LeakyReLU
        ↓
    Conv (128×64×64) + InstanceNorm + LeakyReLU
        ↓
    Conv (256×32×32) + InstanceNorm + LeakyReLU
        ↓
    Conv (512×31×31) + InstanceNorm + LeakyReLU
        ↓
    Output (1×30×30)
    
    輸出解釋 (Output Interpretation):
    - 輸出是 30×30 的特徵圖，每個位置代表一個 patch 的判別結果
    - Output is 30×30 feature map, each position represents a patch classification
    """
    
    def __init__(self, input_channels=3):
        """
        初始化判別器
        Initialize discriminator
        
        參數 (Parameters):
        - input_channels: 輸入通道數 (Input channels, default: 3 for RGB)
        """
        super(Discriminator, self).__init__()
        
        # ===== 卷積層序列 (Convolutional layers) =====
        self.layers = nn.Sequential(
            # 第 1 層 (Layer 1): 3 → 64
            nn.Conv2d(input_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 第 2 層 (Layer 2): 64 → 128
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 第 3 層 (Layer 3): 128 → 256
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 第 4 層 (Layer 4): 256 → 512
            nn.Conv2d(256, 512, kernel_size=4, stride=1, padding=1),
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            
            # 輸出層 (Output layer): 512 → 1
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1)
        )
    
    def forward(self, x):
        """
        前向傳播
        Forward pass
        
        參數 (Parameters):
        - x: 輸入圖像張量 (Input image tensor), shape: (batch_size, 3, 256, 256)
        
        返回 (Returns):
        - 判別結果 (Discrimination result), shape: (batch_size, 1, 30, 30)
        """
        return self.layers(x)


# ============================================================================
# 4. 初始化函數 (Initialization Functions)
# ============================================================================

def initialize_weights(model):
    """
    初始化模型權重
    Initialize model weights
    
    使用高斯分佈初始化卷積層和批歸一化層
    Initialize convolutional and normalization layers with Gaussian distribution
    
    參數 (Parameters):
    - model: 要初始化的模型 (Model to initialize)
    """
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            # 卷積層：均值 0，標準差 0.02 的高斯分佈
            # Convolutional layer: Gaussian with mean 0, std 0.02
            nn.init.normal_(m.weight.data, 0.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)
        
        elif isinstance(m, nn.ConvTranspose2d):
            # 轉置卷積層 (Transposed convolution layer)
            nn.init.normal_(m.weight.data, 0.0, 0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)
        
        elif isinstance(m, nn.InstanceNorm2d):
            # 實例歸一化層 (Instance normalization layer)
            nn.init.constant_(m.weight.data, 1.0)
            nn.init.constant_(m.bias.data, 0.0)


# ============================================================================
# 5. 模型創建函數 (Model Creation Functions)
# ============================================================================

def create_models(device='cuda'):
    """
    創建所有 CycleGAN 模型
    Create all CycleGAN models
    
    返回 (Returns):
    - G