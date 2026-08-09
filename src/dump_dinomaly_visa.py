#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""★★ Dinomaly on VisA: reuse the MVTec-trained Dinomaly model (transfer eval,
same paradigm as PatchCore) and dump anomaly maps for all 12 VisA categories.

This upgrades "method-independence" from 1 benchmark (MVTec AD) to 2
(MVTec AD + VisA) for the reconstruction family.

Output: outputs/dinomaly_visa/<cat>/_raw/*.npy + _meta.json
"""
import sys, os, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from functools import partial

# Dinomaly imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import outputs_dir
from models.uad import ViTill
from models import vit_encoder
from dinov1.utils import trunc_normal_
from models.vision_transformer import Block as VitBlock, bMlp, LinearAttention2
from utils import cal_anomaly_maps, get_gaussian_kernel

import warnings
warnings.filterwarnings("ignore")

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
OUT_BASE = outputs_dir()
MODEL_SAVE = os.path.join(OUT_BASE, 'dinomaly_mvtec_model.pth')

# VisA: use the same images as PatchCore (from existing meta)
VISA_OUTPUTS = os.path.join(OUT_BASE, 'visa')


def build_model():
    """Build ViTill with DINOv2 ViT-B/14 (same as dump_for_gap.py)."""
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


# VisA transform (same as Dinomaly eval: 448 resize, 392 crop)
from dataset import get_data_transforms
image_size, crop_size = 448, 392
data_transform, gt_transform = get_data_transforms(image_size, crop_size)


class VisAImageDataset(Dataset):
    """Load VisA images from existing PatchCore meta (same image set)."""
    def __init__(self, test_images, transform):
        self.test_images = test_images
        self.transform = transform

    def __len__(self):
        return len(self.test_images)

    def __getitem__(self, idx):
        ti = self.test_images[idx]
        img = Image.open(ti['path']).convert('RGB')
        img_t = self.transform(img)
        # Return index, not the dict (avoids collate issues with None mask_path)
        return img_t, idx


def main():
    print('=== Dinomaly on VisA (transfer eval, MVTec-trained model) ===', flush=True)
    print(f'Device: {DEVICE}', flush=True)

    # Build model and load MVTec-trained weights
    model, bottleneck, decoder = build_model()
    model = model.to(DEVICE)
    ckpt = torch.load(MODEL_SAVE, map_location=DEVICE)
    bottleneck.load_state_dict(ckpt['bottleneck'])
    decoder.load_state_dict(ckpt['decoder'])
    model.eval()
    print(f'Loaded model from {MODEL_SAVE}', flush=True)

    gaussian_kernel = get_gaussian_kernel(kernel_size=5, sigma=4).to(DEVICE)
    target_size = 224

    # Process each VisA category
    visa_cats = sorted([d for d in os.listdir(VISA_OUTPUTS)
                        if os.path.isdir(os.path.join(VISA_OUTPUTS, d))
                        and os.path.exists(os.path.join(VISA_OUTPUTS, d, '_meta.json'))])
    print(f'VisA categories: {visa_cats}', flush=True)

    for cat in visa_cats:
        cat_meta_path = os.path.join(VISA_OUTPUTS, cat, '_meta.json')
        with open(cat_meta_path) as f:
            pc_meta = json.load(f)

        test_images = pc_meta['test_images']
        out_cat_dir = os.path.join(OUT_BASE, f'dinomaly_visa', cat)
        raw_dir = os.path.join(out_cat_dir, '_raw')
        os.makedirs(raw_dir, exist_ok=True)

        dataset = VisAImageDataset(test_images, data_transform)
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=2)

        new_meta = {
            'category': cat,
            'dataset': 'dinomaly_visa',
            'input_size': target_size,
            'test_images': []
        }

        with torch.no_grad():
            for img_t, idx in loader:
                img_t = img_t.to(DEVICE)
                en, de = model(img_t)
                amap, _ = cal_anomaly_maps(en, de, out_size=img_t.shape[-1])
                amap = gaussian_kernel(amap)
                amap_224 = F.interpolate(amap, size=(target_size, target_size),
                                         mode='bilinear', align_corners=False)
                amap_np = amap_224[0, 0].cpu().numpy().astype(np.float32)

                ti = test_images[idx]
                stem = ti['stem']
                np.save(os.path.join(raw_dir, f'{stem}.npy'), amap_np)

                new_meta['test_images'].append({
                    'stem': stem,
                    'path': ti['path'],
                    'mask_path': ti.get('mask_path'),
                    'is_normal': bool(ti['is_normal']),
                    'img_score': float(amap_np.max()),
                })

        with open(os.path.join(out_cat_dir, '_meta.json'), 'w') as f:
            json.dump(new_meta, f, indent=2)
        n_anom = sum(1 for t in new_meta['test_images'] if not t['is_normal'])
        print(f'  [{cat}] dumped {len(new_meta["test_images"])} imgs ({n_anom} anomaly)', flush=True)

    print(f'\n=== Dinomaly VisA done ===', flush=True)
    print(f'Run: python src/eval_seg.py --in_dir {OUT_BASE}/dinomaly_visa', flush=True)


if __name__ == '__main__':
    main()
