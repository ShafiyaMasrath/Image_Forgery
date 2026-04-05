"""
Training Script — MobForge-Net
Usage: python train.py --data_dir /path/to/dataset --epochs 50
"""

import os
import time
import argparse
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
import json
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from model.mobforge_net import MobForgeNet, BoundaryAwareLoss


# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────
class ForgeryDataset(Dataset):
    """
    Expects folder structure:
      data_dir/
        images/   ← original images (authentic + forged)
        masks/    ← ground truth binary masks (0=authentic, 255=forged)
                     mask filename must match image filename
    """

    def __init__(self, data_dir, img_size=256, augment=True):
        self.img_dir  = os.path.join(data_dir, 'images')
        self.mask_dir = os.path.join(data_dir, 'masks')
        self.img_size = img_size

        self.files = [
            f for f in os.listdir(self.img_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.tif', '.bmp'))
        ]

        self.img_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                  [0.229, 0.224, 0.225])
        ])
        self.mask_transform = transforms.Compose([
            transforms.Resize((img_size, img_size), interpolation=Image.NEAREST),
            transforms.ToTensor()
        ])

        self.augment = augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname  = self.files[idx]
        img    = Image.open(os.path.join(self.img_dir,  fname)).convert('RGB')
        # Mask file may be same name or with _mask suffix
        mask_path = os.path.join(self.mask_dir, fname)
        if not os.path.exists(mask_path):
            stem, ext = os.path.splitext(fname)
            mask_path = os.path.join(self.mask_dir, stem + '_mask' + ext)
        mask = Image.open(mask_path).convert('L')

        # Augmentation
        if self.augment and np.random.rand() > 0.5:
            img  = img.transpose(Image.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
        if self.augment and np.random.rand() > 0.5:
            img  = img.transpose(Image.FLIP_TOP_BOTTOM)
            mask = mask.transpose(Image.FLIP_TOP_BOTTOM)

        img_t  = self.img_transform(img)
        mask_t = self.mask_transform(mask)
        mask_t = (mask_t > 0.5).float()  # binarize

        return img_t, mask_t, fname


# ─────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────
def compute_metrics(pred, target, threshold=0.5):
    pred_bin = (pred > threshold).float()
    tp = (pred_bin * target).sum().item()
    fp = (pred_bin * (1 - target)).sum().item()
    fn = ((1 - pred_bin) * target).sum().item()
    tn = ((1 - pred_bin) * (1 - target)).sum().item()

    eps = 1e-8
    precision = tp / (tp + fp + eps)
    recall    = tp / (tp + fn + eps)
    f1        = 2 * precision * recall / (precision + recall + eps)
    iou       = tp / (tp + fp + fn + eps)
    dice      = 2 * tp / (2 * tp + fp + fn + eps)
    accuracy  = (tp + tn) / (tp + tn + fp + fn + eps)

    return dict(accuracy=accuracy, precision=precision, recall=recall,
                f1=f1, iou=iou, dice=dice)


# ─────────────────────────────────────────────
# Train
# ─────────────────────────────────────────────
def train(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on: {device}")

    # Model
    model = MobForgeNet(pretrained=True).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"MobForge-Net parameters: {n_params:.2f}M")

    # Dataset
    train_ds = ForgeryDataset(os.path.join(args.data_dir, 'train'), args.img_size)
    val_ds   = ForgeryDataset(os.path.join(args.data_dir, 'val'),   args.img_size, augment=False)
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,  num_workers=4)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False, num_workers=4)
    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    # Loss + optimizer
    criterion = BoundaryAwareLoss(lambda1=1.0, lambda2=1.0, lambda3=0.5)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1 = 0.0
    history = []

    for epoch in range(1, args.epochs + 1):
        # ── Training ──
        model.train()
        train_loss = 0.0
        for imgs, masks, _ in train_dl:
            imgs, masks = imgs.to(device), masks.to(device)
            optimizer.zero_grad()
            preds = model(imgs)
            loss  = criterion(preds, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        scheduler.step()

        # ── Validation ──
        model.eval()
        val_loss = 0.0
        all_metrics = []
        with torch.no_grad():
            for imgs, masks, _ in val_dl:
                imgs, masks = imgs.to(device), masks.to(device)
                preds = model(imgs)
                val_loss += criterion(preds, masks).item()
                all_metrics.append(compute_metrics(preds, masks))

        avg = {k: np.mean([m[k] for m in all_metrics]) for k in all_metrics[0]}
        avg['train_loss'] = train_loss / len(train_dl)
        avg['val_loss']   = val_loss   / len(val_dl)
        history.append(avg)

        print(f"Epoch {epoch:03d}/{args.epochs} | "
              f"Loss {avg['train_loss']:.4f}/{avg['val_loss']:.4f} | "
              f"F1 {avg['f1']:.4f} | IoU {avg['iou']:.4f} | Dice {avg['dice']:.4f}")

        # Save best
        if avg['f1'] > best_f1:
            best_f1 = avg['f1']
            os.makedirs(args.save_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(args.save_dir, 'best_model.pth'))
            print(f"  ★ Best model saved (F1={best_f1:.4f})")

    # Save history
    with open(os.path.join(args.save_dir, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    print("Training complete.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir',   default='data')
    parser.add_argument('--save_dir',   default='checkpoints')
    parser.add_argument('--img_size',   type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epochs',     type=int, default=50)
    parser.add_argument('--lr',         type=float, default=1e-4)
    args = parser.parse_args()
    train(args)
