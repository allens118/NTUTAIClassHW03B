# ============================================================================
# CycleGAN 訓練腳本 (Training Script)
# 功能：訓練 CycleGAN 模型
# ============================================================================

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import os
import time
from tqdm import tqdm
import numpy as np

from config import config
from models import create_models, initialize_weights
from dataset import get_data_loaders
from utils import ImageBuffer, save_checkpoint, load_checkpoint, set_seed

# ============================================================================
# 1. 損失函數 (Loss Functions)
# ============================================================================

class CycleGANLoss:
    """
    CycleGAN 損失函數集合
    CycleGAN Loss Functions Collection
    """
    
    @staticmethod
    def gan_loss(discriminator_output, is_real):
        """
        GAN 損失 (GAN Loss)
        
        功能 (Function):
        判別器損失：判別真假圖像
        Discriminator loss: Discriminate real vs fake images
        
        公式 (Formula):
        - 真實圖像 (Real images): L = -log(D(x))
        - 生成圖像 (Fake images): L = -log(1 - D(G(z)))
        
        參數 (Parameters):
        - discriminator_output: 判別器輸出 (Discriminator output)
        - is_real: 是否為真實圖像 (Whether it's a real image)
        
        返回 (Returns):
        - loss: GAN 損失值 (GAN loss value)
        """
        if is_real:
            # 真實圖像應該被判別為 1
            # Real images should be classified as 1
            target = torch.ones_like(discriminator_output)
        else:
            # 生成圖像應該被判別為 0
            # Fake images should be classified as 0
            target = torch.zeros_like(discriminator_output)
        
        # 使用 MSE 損失 (Use MSE loss)
        loss = nn.MSELoss()(discriminator_output, target)
        return loss
    
    @staticmethod
    def cycle_loss(real_image, reconstructed_image, lambda_cycle=10.0):
        """
        循環一致性損失 (Cycle Consistency Loss)
        
        功能 (Function):
        確保 A → B → A 應該等於 A
        Ensure A → B → A should equal A
        
        公式 (Formula):
        L_cycle = E[|G_B2A(G_A2B(A)) - A|] + E[|G_A2B(G_B2A(B)) - B|]
        
        參數 (Parameters):
        - real_image: 真實圖像 (Real image)
        - reconstructed_image: 重建圖像 (Reconstructed image)
        - lambda_cycle: 循環損失權重 (Cycle loss weight)
        
        返回 (Returns):
        - loss: 循環損失值 (Cycle loss value)
        """
        # L1 損失 (L1 loss)
        loss = nn.L1Loss()(reconstructed_image, real_image)
        return lambda_cycle * loss
    
    @staticmethod
    def identity_loss(real_image, identity_image, lambda_identity=5.0):
        """
        恆等損失 (Identity Loss)
        
        功能 (Function):
        如果輸入已經是目標域，生成器應該保持不變
        If input is already in target domain, generator should keep it unchanged
        
        公式 (Formula):
        L_identity = E[|G_A2B(B) - B|] + E[|G_B2A(A) - A|]
        
        參數 (Parameters):
        - real_image: 真實圖像 (Real image)
        - identity_image: 恆等映射圖像 (Identity mapped image)
        - lambda_identity: 恆等損失權重 (Identity loss weight)
        
        返回 (Returns):
        - loss: 恆等損失值 (Identity loss value)
        """
        # L1 損失 (L1 loss)
        loss = nn.L1Loss()(identity_image, real_image)
        return lambda_identity * loss


# ============================================================================
# 2. 訓練器類 (Trainer Class)
# ============================================================================

class CycleGANTrainer:
    """
    CycleGAN 訓練器
    CycleGAN Trainer
    
    功能 (Function):
    管理整個訓練過程，包括：
    - 4 個網絡（2 個生成器 + 2 個判別器）
    - 3 個優化器
    - 損失計算和反向傳播
    - 檢查點保存和加載
    
    Manages the entire training process including:
    - 4 networks (2 generators + 2 discriminators)
    - 3 optimizers
    - Loss calculation and backpropagation
    - Checkpoint saving and loading
    """
    
    def __init__(self, config):
        """
        初始化訓練器
        Initialize trainer
        
        參數 (Parameters):
        - config: 配置對象 (Configuration object)
        """
        self.config = config
        self.device = torch.device(config.DEVICE)
        
        # 創建模型 (Create models)
        print("Creating models...")
        self.G_A2B, self.G_B2A, self.D_A, self.D_B = create_models(self.device)
        
        # 創建優化器 (Create optimizers)
        print("Creating optimizers...")
        self.optimizer_G = optim.Adam(
            list(self.G_A2B.parameters()) + list(self.G_B2A.parameters()),
            lr=config.LEARNING_RATE,
            betas=(config.BETA1, config.BETA2)
        )
        
        self.optimizer_D_A = optim.Adam(
            self.D_A.parameters(),
            lr=config.LEARNING_RATE,
            betas=(config.BETA1, config.BETA2)
        )
        
        self.optimizer_D_B = optim.Adam(
            self.D_B.parameters(),
            lr=config.LEARNING_RATE,
            betas=(config.BETA1, config.BETA2)
        )
        
        # 創建圖像緩衝區 (Create image buffers)
        self.fake_A_buffer = ImageBuffer(config.POOL_SIZE)
        self.fake_B_buffer = ImageBuffer(config.POOL_SIZE)
        
        # 創建檢查點目錄 (Create checkpoint directory)
        os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(config.SAMPLE_DIR, exist_ok=True)
        
        # 初始化訓練狀態 (Initialize training state)
        self.start_epoch = 0
        self.losses = {
            'G_loss': [],
            'D_A_loss': [],
            'D_B_loss': [],
            'cycle_loss': [],
            'identity_loss': []
        }
    
    def train_epoch(self, loader_A, loader_B, epoch):
        """
        訓練一個 epoch
        Train one epoch
        
        訓練步驟 (Training steps):
        1️⃣ 訓練生成器 (Train generators)
        2️⃣ 訓練判別器 A (Train discriminator A)
        3️⃣ 訓練判別器 B (Train discriminator B)
        
        參數 (Parameters):
        - loader_A: 馬匹數據加載器 (Horse data loader)
        - loader_B: 斑馬數據加載器 (Zebra data loader)
        - epoch: 當前 epoch 數 (Current epoch number)
        """
        self.G_A2B.train()
        self.G_B2A.train()
        self.D_A.train()
        self.D_B.train()
        
        # 初始化損失累計器 (Initialize loss accumulators)
        total_G_loss = 0
        total_D_A_loss = 0
        total_D_B_loss = 0
        total_cycle_loss = 0
        total_identity_loss = 0
        
        # 創建進度條 (Create progress bar)
        pbar = tqdm(zip(loader_A, loader_B), 
                   total=min(len(loader_A), len(loader_B)),
                   desc=f"Epoch {epoch+1}/{self.config.NUM_EPOCHS}")
        
        for real_A, real_B in pbar:
            real_A = real_A.to(self.device)
            real_B = real_B.to(self.device)
            
            # ===== 訓練生成器 (Train Generators) =====
            self.optimizer_G.zero_grad()
            
            # 前向傳播 (Forward pass)
            fake_B = self.G_A2B(real_A)  # A → B
            fake_A = self.G_B2A(real_B)  # B → A
            
            # 循環重建 (Cycle reconstruction)
            reconstructed_A = self.G_B2A(fake_B)  # B → A → B → A
            reconstructed_B = self.G_A2B(fake_A)  # A → B → A → B
            
            # 恆等映射 (Identity mapping)
            identity_A = self.G_B2A(real_A)  # A 通過 G_B2A
            identity_B = self.G_A2B(real_B)  # B 通過 G_A2B
            
            # 計算 GAN 損失 (Calculate GAN loss)
            gan_loss_A2B = CycleGANLoss.gan_loss(
                self.D_B(fake_B), is_real=True
            )
            gan_loss_B2A = CycleGANLoss.gan_loss(
                self.D_A(fake_A), is_real=True
            )
            gan_loss = gan_loss_A2B + gan_loss_B2A
            
            # 計算循環損失 (Calculate cycle loss)
            cycle_loss = (
                CycleGANLoss.cycle_loss(real_A, reconstructed_A, 
                                       self.config.LAMBDA_CYCLE) +
                CycleGANLoss.cycle_loss(real_B, reconstructed_B, 
                                       self.config.LAMBDA_CYCLE)
            )
            
            # 計算恆等損失 (Calculate identity loss)
            identity_loss = (
                CycleGANLoss.identity_loss(real_A, identity_A, 
                                          self.config.LAMBDA_IDENTITY) +
                CycleGANLoss.identity_loss(real_B, identity_B, 
                                          self.config.LAMBDA_IDENTITY)
            )
            
            # 總生成器損失 (Total generator loss)
            G_loss = (self.config.LAMBDA_GAN * gan_loss + 
                     cycle_loss + identity_loss)
            
            # 反向傳播 (Backward pass)
            G_loss.backward()
            self.optimizer_G.step()
            
            # ===== 訓練判別器 A (Train Discriminator A) =====
            self.optimizer_D_A.zero_grad()
            
            # 真實圖像 (Real images)
            real_A_output = self.D_A(real_A)
            loss_D_A_real = CycleGANLoss.gan_loss(real_A_output, is_real=True)
            
            # 生成圖像（從緩衝區） (Fake images from buffer)
            fake_A_buffer = self.fake_A_buffer.query(fake_A.detach())
            fake_A_output = self.D_A(fake_A_buffer)
            loss_D_A_fake = CycleGANLoss.gan_loss(fake_A_output, is_real=False)
            
            # 判別器 A 總損失 (Total discriminator A loss)
            D_A_loss = (loss_D_A_real + loss_D_A_fake) / 2
            
            # 反向傳播 (Backward pass)
            D_A_loss.backward()
            self.optimizer_D_A.step()
            
            # ===== 訓練判別器 B (Train Discriminator B) =====
            self.optimizer_D_B.zero_grad()
            
            # 真實圖像 (Real images)
            real_B_output = self.D_B(real_B)
            loss_D_B_real = CycleGANLoss.gan_loss(real_B_output, is_real=True)
            
            # 生成圖像（從緩衝區） (Fake images from buffer)
            fake_B_buffer = self.fake_B_buffer.query(fake_B.detach())
            fake_B_output = self.D_B(fake_B_buffer)
            loss_D_B_fake = CycleGANLoss.gan_loss(fake_B_output, is_real=False)
            
            # 判別器 B 總損失 (Total discriminator B loss)
            D_B_loss = (loss_D_B_real + loss_D_B_fake) / 2
            
            # 反向傳播 (Backward pass)
            D_B_loss.backward()
            self.optimizer_D_B.step()
            
            # 累計損失 (Accumulate losses)
            total_G_loss += G_loss.item()
            total_D_A_loss += D_A_loss.item()
            total_D_B_loss += D_B_loss.item()
            total_cycle_loss += cycle_loss.item()
            total_identity_loss += identity_loss.item()
            
            # 更新進度條 (Update progress bar)
            pbar.set_postfix({
                'G': f'{G_loss.item():.4f}',
                'D_A': f'{D_A_loss.item():.4f}',
                'D_B': f'{D_B_loss.item():.4f}'
            })
        
        # 計算平均損失 (Calculate average losses)
        num_batches = min(len(loader_A), len(loader_B))
        avg_G_loss = total_G_loss / num_batches
        avg_D_A_loss = total_D_A_loss / num_batches
        avg_D_B_loss = total_D_B_loss / num_batches
        avg_cycle_loss = total_cycle_loss / num_batches
        avg_identity_loss = total_identity_loss / num_batches
        
        # 記錄損失 (Record losses)
        self.losses['G_loss'].append(avg_G_loss)
        self.losses['D_A_loss'].append(avg_D_A_loss)
        self.losses['D_B_loss'].append(avg_D_B_loss)
        self.losses['cycle_loss'].append(avg_cycle_loss)
        self.losses['identity_loss'].append(avg_identity_loss)
        
        print(f"\nEpoch {epoch+1} Summary:")
        print(f"  G Loss: {avg_G_loss:.4f}")
        print(f"  D_A Loss: {avg_D_A_loss:.4f}")
        print(f"  D_B Loss: {avg_D_B_loss:.4f}")
        print(f"  Cycle Loss: {avg_cycle_loss:.4f}")
        print(f"  Identity Loss: {avg_identity_loss:.4f}")
    
    def save_checkpoint(self, epoch):
        """
        保存訓練檢查點
        Save training checkpoint
        
        保存內容 (Saved content):
        - 2 個生成器的權重 (2 generators' weights)
        - 2 個判別器的權重 (2 discriminators' weights)
        - 3 個優化器的狀態 (3 optimizers' states)
        - 當前 epoch 數 (Current epoch number)
        - 損失歷史 (Loss history)
        
        參數 (Parameters):
        - epoch: 當前 epoch 數 (Current epoch number)
        """
        checkpoint = {
            'epoch': epoch,
            'G_A2B': self.G_A2B.state_dict(),
            'G_B2A': self.G_B2A.state_dict(),
            'D_A': self.D_A.state_dict(),
            'D_B': self.D_B.state_dict(),
            'optimizer_G': self.optimizer_G.state_dict(),
            'optimizer_D_A': self.optimizer_D_A.state_dict(),
            'optimizer_D_B': self.optimizer_D_B.state_dict(),
            'losses': self.losses
        }
        
        checkpoint_path = os.path.join(
            self.config.CHECKPOINT_DIR,
            f'checkpoint_epoch_{epoch}.pth'
        )
        
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path):
        """
        加載訓練檢查點
        Load training checkpoint
        
        參數 (Parameters):
        - checkpoint_path: 檢查點文件路徑 (Checkpoint file path)
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.G_A2B.load_state_dict(checkpoint['G_A2B'])
        self.G_B2A.load_state_dict(checkpoint['G_B2A'])
        self.D_A.load_state_dict(checkpoint['D_A'])
        self.D_B.load_state_dict(checkpoint['D_B'])
        
        self.optimizer_G.load_state_dict(checkpoint['optimizer_G'])
        self.optimizer_D_A.load_state_dict(checkpoint['optimizer_D_A'])
        self.optimizer_D_B.load_state_dict(checkpoint['optimizer_D_B'])
        
        self.start_epoch = checkpoint['epoch'] + 1
        self.losses = checkpoint['losses']
        
        print(f"Checkpoint loaded: {checkpoint_path}")
        print(f"Resuming from epoch {self.start_epoch}")


# ============================================================================
# 3. 主訓練函數 (Main Training Function)
# ============================================================================

def main():
    """
    主訓練函數
    Main training function
    """
    # 設置隨機種子 (Set random seed)
    set_seed(42)
    
    # 創建訓練器 (Create trainer)
    trainer = CycleGANTrainer(config)
    
    # 加載數據 (Load data)
    print("Loading data...")
    loader_A, loader_B = get_data_loaders(
        dataset_path=config.DATASET_PATH,
        batch_size=config.BATCH_SIZE,
        image_size=config.IMAGE_SIZE,
        num_workers=config.NUM_WORKERS
    )
    
    # 訓練循環 (Training loop)
    print("Starting training...")
    start_time = time.time()
    
    for epoch in range(trainer.start_epoch, config.NUM_EPOCHS):
        # 訓練一個 epoch (Train one epoch)
        trainer.train_epoch(loader_A, loader_B, epoch)
        
        # 保存檢查點 (Save checkpoint)
        if (epoch + 1) % config.SAVE_INTERVAL == 0:
            trainer.save_checkpoint(epoch)
    
    # 訓練完成 (Training completed)
    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time/3600:.2f} hours")
    
    # 保存最終模型 (Save final models)
    trainer.save_checkpoint(config.NUM_EPOCHS - 1)


if __name__ == '__main__':
    main()
