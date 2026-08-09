#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""★★ EfficientAD direct training loop (bypasses anomalib Engine/Lightning).

Root cause: anomalib's PyTorch Lightning Engine adds ~10s overhead per step
(validation, callbacks, data module). Direct forward+backward = 78ms/step.
This script trains the model directly, achieving 50 epochs × 15 cats in ~50min.

Output: outputs/efficientad_full_mvtec/<cat>/_raw/*.npy
"""
import os, sys, json, time, glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import outputs_dir, data_dir

OUT_BASE = outputs_dir()
DATA_ROOT = os.path.join(data_dir(), 'mvtec')
IMAGENETTE = os.path.join(data_dir(), 'imagenette')
DEVICE = 'cuda'
TARGET_SIZE = 224

CATS = ['bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut',
        'leather', 'metal_nut', 'pill', 'screw', 'tile', 'toothbrush',
        'transistor', 'wood', 'zipper']
EPOCHS = 100
BATCH_SIZE = 4
LR = 1e-4

TRANSFORM = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def load_train_images(cat):
    """Load MVTec train images for one category."""
    train_dir = os.path.join(DATA_ROOT, cat, 'train', 'good')
    if not os.path.isdir(train_dir):
        return []
    imgs = []
    for f in sorted(os.listdir(train_dir)):
        if f.lower().endswith(('.png', '.jpg', '.jpeg')):
            img = Image.open(os.path.join(train_dir, f)).convert('RGB')
            imgs.append(TRANSFORM(img))
    return torch.stack(imgs) if imgs else []


def preload_imagenette():
    """Pre-load imagenette into RAM."""
    print("Loading imagenette...", flush=True)
    files = sorted(glob.glob(os.path.join(IMAGENETTE, '**', '*.JPEG'), recursive=True))
    imgs = [TRANSFORM(Image.open(f).convert('RGB')) for f in files]
    bank = torch.stack(imgs)
    print(f"  {len(files)} images, {bank.shape}, {bank.nelement()*4/1e9:.1f}GB", flush=True)
    return bank


def train_one_cat(model, train_imgs, imagenet_bank, cat):
    """Direct training loop for one category."""
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)

    n = len(train_imgs)
    steps_per_epoch = (n + BATCH_SIZE - 1) // BATCH_SIZE
    total_steps = EPOCHS * steps_per_epoch
    n_imagenet = len(imagenet_bank)

    step = 0
    t0 = time.time()
    for epoch in range(EPOCHS):
        perm = torch.randperm(n)
        for i in range(0, n, BATCH_SIZE):
            idx = perm[i:i+BATCH_SIZE]
            batch = train_imgs[idx].to(DEVICE)
            # Random imagenet sample
            inet_idx = torch.randint(0, n_imagenet, (1,))
            inet_batch = imagenet_bank[inet_idx].to(DEVICE)

            optimizer.zero_grad()
            # model.forward returns (loss_st, loss_ae, loss_stae) in training mode
            loss_st, loss_ae, loss_stae = model(batch, inet_batch)
            loss = loss_st + loss_ae + loss_stae
            loss.backward()
            optimizer.step()
            step += 1

        if (epoch + 1) % 10 == 0:
            elapsed = time.time() - t0
            print(f"  {cat} epoch {epoch+1}/{EPOCHS} loss={loss.item():.4f} "
                  f"({elapsed:.0f}s, {elapsed/(epoch+1):.1f}s/epoch)", flush=True)

    elapsed = time.time() - t0
    print(f"  {cat} done: {EPOCHS} epochs in {elapsed:.0f}s ({elapsed/60:.1f}min)", flush=True)


def dump_npy(model, cat, test_items):
    """Dump anomaly maps."""
    cat_out = os.path.join(OUT_BASE, 'efficientad_full_mvtec', cat)
    raw_dir = os.path.join(cat_out, '_raw')
    os.makedirs(raw_dir, exist_ok=True)
    meta = {'category': cat, 'dataset': 'efficientad_full_mvtec',
            'input_size': TARGET_SIZE, 'test_images': []}
    seen = {}
    model.eval()

    for img_path, mask_path, is_normal in test_items:
        try:
            img = Image.open(img_path).convert('RGB').resize((256, 256), Image.BILINEAR)
            img_t = torch.from_numpy(np.array(img)).float() / 255.0
            img_t = img_t.permute(2, 0, 1).unsqueeze(0).to(DEVICE)
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(DEVICE)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(DEVICE)
            img_t = (img_t - mean) / std

            with torch.no_grad():
                outputs = model(img_t, normalize=False)
            # Inference mode returns InferenceBatch(anomaly_maps, scores)
            amap = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
            if hasattr(amap, 'anomaly_map'):
                amap = amap.anomaly_map
            if amap.dim() == 4: amap = amap[0, 0]
            elif amap.dim() == 3: amap = amap[0]

            amap_np = amap.cpu().numpy().astype(np.float32)
            amap_224 = F.interpolate(
                torch.from_numpy(amap_np)[None, None],
                size=(TARGET_SIZE, TARGET_SIZE),
                mode='bilinear', align_corners=False
            )[0, 0].numpy().astype(np.float32)

            fname = os.path.basename(img_path)
            stem_base = os.path.splitext(fname)[0]
            parent = os.path.basename(os.path.dirname(img_path))
            stem = f'{parent}_{stem_base}'
            if stem in seen:
                seen[stem] += 1
                stem = f'{stem}_{seen[stem]}'
            else:
                seen[stem] = 0

            np.save(os.path.join(raw_dir, f'{stem}.npy'), amap_224)
            meta['test_images'].append({
                'stem': stem, 'path': img_path,
                'mask_path': mask_path, 'is_normal': is_normal,
                'img_score': float(amap_224.max()),
            })
        except Exception as e:
            print(f'    ERROR: {str(e)[:100]}', flush=True)

    with open(os.path.join(cat_out, '_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print(f'  dumped {len(meta["test_images"])} imgs', flush=True)


def main():
    from anomalib.models.image import EfficientAd

    print(f'=== EfficientAD DIRECT training ({EPOCHS} epochs) ===', flush=True)
    torch.set_float32_matmul_precision('high')

    # Pre-load imagenette
    imagenet_bank = preload_imagenette()

    t_total = time.time()
    for ci, cat in enumerate(CATS, 1):
        print(f'\n[{ci}/{len(CATS)}] {cat}', flush=True)

        # Load train images
        train_imgs = load_train_images(cat)
        if len(train_imgs) == 0:
            print(f'  SKIP: no train images', flush=True)
            continue
        print(f'  train: {len(train_imgs)} images', flush=True)

        # Build fresh model
        model = EfficientAd().model.to(DEVICE)

        # Train
        train_one_cat(model, train_imgs, imagenet_bank, cat)

        # Collect test items
        test_items = []
        test_dir = os.path.join(DATA_ROOT, cat, 'test')
        gt_dir = os.path.join(DATA_ROOT, cat, 'ground_truth')
        for defect in sorted(os.listdir(test_dir)):
            dpath = os.path.join(test_dir, defect)
            if not os.path.isdir(dpath): continue
            for f in sorted(os.listdir(dpath)):
                if not f.lower().endswith(('.png', '.jpg')): continue
                img_path = os.path.join(dpath, f)
                is_normal = (defect == 'good')
                mask_path = None
                if not is_normal:
                    stem = os.path.splitext(f)[0]
                    mp = os.path.join(gt_dir, defect, f'{stem}_mask.png')
                    if os.path.exists(mp): mask_path = mp
                test_items.append((img_path, mask_path, is_normal))

        # Dump
        dump_npy(model, cat, test_items)

        # Free memory
        del model
        torch.cuda.empty_cache()

    elapsed = time.time() - t_total
    print(f'\n=== ALL DONE in {elapsed/60:.0f}min ===', flush=True)
    print(f'Run: python src/eval_seg.py --in_dir {OUT_BASE}/efficientad_full_mvtec', flush=True)


if __name__ == '__main__':
    main()
