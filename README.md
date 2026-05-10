# CycleGAN Horse2Zebra — NTUT AI Class HW03

簡短說明：本專案為 CycleGAN（無配對影像轉換）的實作範例，針對 Horse2Zebra 任務實作生成器、判別器、訓練流程、評估與視覺化工具。

Brief: This repository implements CycleGAN for unpaired image-to-image translation, focused on the Horse2Zebra dataset.

---

## 主要內容 / What’s inside

- `config.py` — 全域配置
- `dataset.py` — 資料集與 `DataLoader`
- `models.py` — `Generator` / `Discriminator` / helpers
- `train.py` — 訓練流程與 checkpoint
- `evaluate.py` — 模型推論與批次轉換
- `utils.py` — 工具函式（緩衝區、儲存、種子）
- `visualize.py` — 結果可視化
- `HW3_B_CycleGAN.pdf` — 作業說明（若存在）
- `docs/` — 每檔中英說明（中文為繁體）

---

## 快速開始 / Quickstart

1. 安裝依賴：

```powershell
pip install -r requirements.txt
```

2. 準備資料：將 Horse2Zebra 數據放到 `data/horse2zebra/`，資料夾結構如下：

```
data/horse2zebra/
  ├── trainA/
  ├── trainB/
  ├── testA/
  └── testB/
```

3. 訓練模型：

```powershell
python train.py
```

4. 推論（單張或批次）：

```powershell
python evaluate.py
```

5. 可視化：使用 `visualize.py` 中的 `plot_losses` 或 `visualize_translation`。

---

## 文件與說明 / Documentation

我已在 `docs/` 新增每個主要程式檔的中英文說明（中文為繁體）：

- `docs/README_summary.md`（檔案索引）
- `docs/config.md`
- `docs/dataset.md`
- `docs/models.md`
- `docs/train.md`
- `docs/evaluate.md`
- `docs/utils.md`
- `docs/visualize.md`

請參考 `docs/` 取得每個檔案的重要函式與用途說明。

---

## 推送到 GitHub / Push to GitHub

我會幫你把專案 push 到 `git@github.com:allens118/NTUTAIClassHW03B.git`。請在本機確認：

- 已安裝 Git (`git --version`)
- 已設定 SSH 金鑰，並將公鑰加入 GitHub（或使用 HTTPS 並已登入）

我會自動執行：初始化 Git（如果尚未）、設定本地 commit 使用者名稱、commit 改動、並嘗試推到 `main` 分支。

若推送失敗我會回報錯誤訊息並提供解法（例如如何產生/加入 SSH key）。

---

## 參考文獻 / Reference

Zhu et al., "Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks", ICCV 2017.

---

## 授權 / License

MIT License
