#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Dinomaly → gap analysis pipeline.
Trains Dinomaly (ViT-B/14 + DINOv2-reg) on MVTec AD (unified multi-class),
then dumps per-category anomaly maps as .npy (224×224 float32) in the format
expected by src/eval_seg.py.

Output: outputs/dinomaly_mvtec/<cat>/_raw/<stem>.npy + _meta.json

After this script finishes, run:
  python src/eval_seg.py --in_dir outputs/dinomaly_mvtec
to get the macro gap for Dinomaly.
"""
import sys, os, json, time, random, shutil
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset
from torchvision.datasets import ImageFolder
from functools import partial

# Dinomaly imports (this script lives in external/Dinomaly/)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import outputs_dir
from models.uad import ViTill
from models import vit_encoder
from dinov1.utils import trunc_normal_
from models.vision_transformer import Block as VitBlock, bMlp, LinearAttention2
from dataset import MVTecDataset, get_data_transforms
from utils import global_cosine_hm_percent, WarmCosineScheduler, cal_anomaly_maps, get_gaussian_kernel
from optimizers import StableAdamW

import warnings
warnings.filterwarnings("ignore")

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
OUT_BASE = outputs_dir()
MODEL_SAVE = os.path.join(OUT_BASE, 'dinomaly_mvtec_model.pth')

MVTEC_CATS = ['carpet', 'grid', 'leather', 'tile', 'wood',
              'bottle', 'cable', 'capsule', 'hazelnut', 'metal_nut',
              'pill', 'screw', 'toothbrush', 'transistor', 'zipper']


def setup_seed(seed=1):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model():
    """Build ViTill with DINOv2 ViT-B/14 (non-reg, cached locally to avoid SSL issues)."""
    encoder = vit_encoder.load('dinov2_vit_base_14')
    embed_dim, num_heads = 768, 12
    target_layers = [2, 3, 4, 5, 6, 7, 8, 9]
    fuse_layer_encoder = [[0, 1, 2, 3], [4, 5, 6, 7]]
    fuse_layer_decoder = [[0, 1, 2, 3], [4, 5, 6, 7]]

    bottleneck = nn.ModuleList([bMlp(embed_dim, embed_dim * 4, embed_dim, drop=0.2)])
    decoder = nn.ModuleList([
        VitBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=4.,
                 qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-8),
                 attn=LinearAttention2)
        for _ in range(8)
    ])

    model = ViTill(encoder=encoder, bottleneck=bottleneck, decoder=decoder,
                   target_layers=target_layers, mask_neighbor_size=0,
                   fuse_layer_encoder=fuse_layer_encoder,
                   fuse_layer_decoder=fuse_layer_decoder)
    return model, bottleneck, decoder


def train(model, trainable, train_loader, total_iters=10000):
    """Train decoder + bottleneck on unified MVTec train set."""
    optimizer = StableAdamW([{'params': trainable.parameters()}],
                            lr=2e-3, betas=(0.9, 0.999), weight_decay=1e-4,
                            amsgrad=True, eps=1e-10)
    lr_scheduler = WarmCosineScheduler(optimizer, base_value=2e-3, final_value=2e-4,
                                       total_iters=total_iters, warmup_iters=100)
    model.train()
    it = 0
    t0 = time.time()
    for epoch in range(int(np.ceil(total_iters / max(1, len(train_loader))))):
        for img, label in train_loader:
            img = img.to(DEVICE)
            en, de = model(img)
            p_final = 0.9
            p = min(p_final * it / 1000, p_final)
            loss = global_cosine_hm_percent(en, de, p=p, factor=0.1)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm(trainable.parameters(), max_norm=0.1)
            optimizer.step()
            lr_scheduler.step()
            it += 1
            if it % 500 == 0:
                elapsed = time.time() - t0
                print(f'  iter {it}/{total_iters}  loss={loss.item():.4f}  '
                      f'elapsed={elapsed/60:.1f}min', flush=True)
            if it >= total_iters:
                break
        if it >= total_iters:
            break
    print(f'Training done in {(time.time()-t0)/60:.1f} min', flush=True)


def dump_npy(model, item_list, test_data_list, dataset_name='mvtec'):
    """Dump per-category anomaly maps as .npy for eval_seg.py."""
    model.eval()
    out_dir_base = os.path.join(OUT_BASE, f'dinomaly_{dataset_name}')
    os.makedirs(out_dir_base, exist_ok=True)
    target_size = 224
    gaussian_kernel = get_gaussian_kernel(kernel_size=5, sigma=4).to(DEVICE)

    for item, test_data in zip(item_list, test_data_list):
        cat_dir = os.path.join(out_dir_base, item)
        raw_dir = os.path.join(cat_dir, '_raw')
        os.makedirs(raw_dir, exist_ok=True)
        test_loader = DataLoader(test_data, batch_size=1, shuffle=False, num_workers=2)

        meta = {'category': item, 'dataset': f'dinomaly_{dataset_name}',
                'input_size': target_size, 'test_images': []}
        seen_stems = {}

        with torch.no_grad():
            for batch in test_loader:
                # MVTecDataset returns (img, gt, label, img_path)
                img, gt, label, img_path = batch
                img = img.to(DEVICE)
                en, de = model(img)
                amap, _ = cal_anomaly_maps(en, de, out_size=img.shape[-1])
                # Gaussian smooth (same as Dinomaly eval)
                amap = gaussian_kernel(amap)
                # Resize to 224
                amap_224 = F.interpolate(amap, size=(target_size, target_size),
                                         mode='bilinear', align_corners=False)
                amap_np = amap_224[0, 0].cpu().numpy().astype(np.float32)

                # Stem from img_path
                path = img_path[0]  # batch_size=1
                fname = os.path.basename(path)
                stem_base = os.path.splitext(fname)[0]
                parent = os.path.basename(os.path.dirname(path))
                stem = f'{parent}_{stem_base}'
                if stem in seen_stems:
                    seen_stems[stem] += 1
                    stem = f'{stem}_{seen_stems[stem]}'
                else:
                    seen_stems[stem] = 0

                np.save(os.path.join(raw_dir, f'{stem}.npy'), amap_np)

                is_normal = (label.item() == 0)
                mask_path = None
                if not is_normal:
                    # MVTec mask: <cat_root>/ground_truth/<defect>/<stem>_mask.png
                    # path = .../<cat>/test/<defect>/<stem>.png -> need 3 dirname to get <cat>
                    cat_root = os.path.dirname(os.path.dirname(os.path.dirname(path)))
                    defect = parent
                    mp = os.path.join(cat_root, 'ground_truth', defect, f'{stem_base}_mask.png')
                    if os.path.exists(mp):
                        mask_path = mp

                meta['test_images'].append({
                    'stem': stem,
                    'path': path,
                    'mask_path': mask_path,
                    'is_normal': bool(is_normal),
                    'img_score': float(amap_np.max()),
                })

        with open(os.path.join(cat_dir, '_meta.json'), 'w') as f:
            json.dump(meta, f, indent=2)
        n_anom = sum(1 for t in meta['test_images'] if not t['is_normal'])
        print(f'  [{item}] dumped {len(meta["test_images"])} imgs ({n_anom} anomaly)', flush=True)


def main():
    data_path = 'D:/datasets/MVTec_AD/extracted'
    print(f'=== Dinomaly on MVTec AD ===', flush=True)
    print(f'Data path: {data_path}', flush=True)
    print(f'Device: {DEVICE}', flush=True)

    setup_seed(1)
    image_size, crop_size = 448, 392
    data_transform, gt_transform = get_data_transforms(image_size, crop_size)

    # Load datasets
    train_data_list, test_data_list = [], []
    for i, item in enumerate(MVTEC_CATS):
        train_path = os.path.join(data_path, item, 'train')
        test_path = os.path.join(data_path, item)
        if not os.path.isdir(train_path):
            print(f'  WARN: {item} train dir not found, skipping', flush=True)
            continue
        train_data = ImageFolder(root=train_path, transform=data_transform)
        train_data.classes = item
        train_data.class_to_idx = {item: i}
        train_data.samples = [(s[0], i) for s in train_data.samples]
        test_data = MVTecDataset(root=test_path, transform=data_transform,
                                 gt_transform=gt_transform, phase='test')
        train_data_list.append(train_data)
        test_data_list.append(test_data)

    train_data = ConcatDataset(train_data_list)
    train_loader = DataLoader(train_data, batch_size=16, shuffle=True,
                              num_workers=4, drop_last=True)
    print(f'Train images: {len(train_data)}, Categories: {len(MVTEC_CATS)}', flush=True)

    # Build model
    model, bottleneck, decoder = build_model()
    model = model.to(DEVICE)
    trainable = nn.ModuleList([bottleneck, decoder])
    for m in trainable.modules():
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.01, a=-0.03, b=0.03)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    # Check if model already saved (resume from crash)
    if os.path.exists(MODEL_SAVE):
        print(f'Loading saved model from {MODEL_SAVE}', flush=True)
        ckpt = torch.load(MODEL_SAVE, map_location=DEVICE)
        bottleneck.load_state_dict(ckpt['bottleneck'])
        decoder.load_state_dict(ckpt['decoder'])
    else:
        # Train
        train(model, trainable, train_loader, total_iters=10000)
        # Save
        torch.save({'bottleneck': bottleneck.state_dict(),
                    'decoder': decoder.state_dict()}, MODEL_SAVE)
        print(f'Model saved to {MODEL_SAVE}', flush=True)

    # Dump
    dump_npy(model, MVTEC_CATS, test_data_list, 'mvtec')
    print('\n=== Dinomaly MVTec AD done ===', flush=True)
    print(f'Run: python src/eval_seg.py --in_dir {OUT_BASE}/dinomaly_mvtec', flush=True)


if __name__ == '__main__':
    main()
