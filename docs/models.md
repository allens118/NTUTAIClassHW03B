# `models.py` 文件說明

## 檔案用途 / File Purpose

**中文（繁體）**：定義 CycleGAN 的核心神經網路結構，包括殘差塊、生成器、判別器，以及模型初始化與建立函式。

**English**: Defines the core CycleGAN neural network structures, including residual blocks, generators, discriminators, and model initialization/creation helpers.

## 重要類別與函式 / Important Classes and Functions

### `ResidualBlock`
- **中文（繁體）**：殘差塊，透過 skip connection 保留輸入特徵並改善梯度傳遞。
- **English**: Residual block that preserves input features and improves gradient flow through a skip connection.

#### `__init__(in_channels)`
- **中文（繁體）**：建立兩層卷積與 InstanceNorm 的殘差結構。
- **English**: Builds a two-convolution residual structure with InstanceNorm.

#### `forward(x)`
- **中文（繁體）**：執行前向傳播，輸出為原輸入加上殘差分支結果。
- **English**: Performs the forward pass and outputs the input plus the residual branch result.

### `Generator`
- **中文（繁體）**：CycleGAN 生成器，將影像從一個域轉換到另一個域。
- **English**: CycleGAN generator that translates images from one domain to another.

#### `__init__(input_channels=3, output_channels=3, num_residual_blocks=9)`
- **中文（繁體）**：建立編碼器、9 個殘差塊與解碼器的完整生成器架構。
- **English**: Builds the full generator architecture with an encoder, 9 residual blocks, and a decoder.

#### `forward(x)`
- **中文（繁體）**：依序通過初始層、編碼器、殘差塊、解碼器與輸出層，產生轉換結果。
- **English**: Passes input through the initial layer, encoder, residual blocks, decoder, and output layer to produce translated images.

### `Discriminator`
- **中文（繁體）**：PatchGAN 判別器，用來判斷影像區域是否真實。
- **English**: PatchGAN discriminator used to judge whether image patches are real.

#### `__init__(input_channels=3)`
- **中文（繁體）**：建立多層卷積式判別器，輸出 patch 級別判別圖。
- **English**: Builds a multi-layer convolutional discriminator that outputs a patch-level prediction map.

#### `forward(x)`
- **中文（繁體）**：將輸入影像送入判別器並回傳 patch 真偽分數。
- **English**: Feeds the input image to the discriminator and returns patch-wise realism scores.

### `initialize_weights(model)`
- **中文（繁體）**：初始化卷積層、轉置卷積層與 InstanceNorm 權重，讓訓練更穩定。
- **English**: Initializes convolution, transposed convolution, and InstanceNorm weights for more stable training.

### `create_models(device='cuda')`
- **中文（繁體）**：建立 CycleGAN 所需的兩個生成器與兩個判別器，並放到指定裝置上。
- **English**: Creates the two generators and two discriminators required by CycleGAN and moves them to the specified device.
