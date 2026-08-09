"""EfficientAD inference on MVTec AD using anomalib with pretrained weights."""
import os, sys, json, time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from anomalib.models.image import EfficientAd
from anomalib.data import MVTecAD
from anomalib.engine import Engine

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import outputs_dir, data_dir

import warnings
warnings.filterwarnings("ignore")

OUT_BASE = outputs_dir()
TARGET_SIZE = 224
DATA_ROOT = os.path.join(data_dir(), 'mvtec')

CATS = ['bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut',
        'leather', 'metal_nut', 'pill', 'screw', 'tile', 'toothbrush',
        'transistor', 'wood', 'zipper']


def dump_npy(model, cat, test_items):
    """Dump per-pixel anomaly maps for one category."""
    cat_out = os.path.join(OUT_BASE, 'efficientad_mvtec', cat)
    raw_dir = os.path.join(cat_out, '_raw')
    os.makedirs(raw_dir, exist_ok=True)
    meta = {'category': cat, 'dataset': 'efficientad_mvtec',
            'input_size': TARGET_SIZE, 'test_images': []}
    seen = {}
    model.eval()
    model = model.to('cuda')

    for img_path, mask_path, is_normal in test_items:
        try:
            img = Image.open(img_path).convert('RGB').resize((256, 256), Image.BILINEAR)
            img_t = torch.from_numpy(np.array(img)).float() / 255.0
            img_t = img_t.permute(2, 0, 1).unsqueeze(0).to('cuda')
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to('cuda')
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to('cuda')
            img_t = (img_t - mean) / std

            with torch.no_grad():
                outputs = model.forward(img_t)

            amap = None
            if isinstance(outputs, dict):
                for k in ['anomaly_map', 'anomaly_maps']:
                    if k in outputs:
                        amap = outputs[k]
                        break
            if amap is None:
                continue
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
    print('=== EfficientAD on MVTec AD ===', flush=True)
    out_dir = os.path.join(OUT_BASE, 'efficientad_mvtec')
    os.makedirs(out_dir, exist_ok=True)

    for ci, cat in enumerate(CATS, 1):
        print(f'\n[{ci}/{len(CATS)}] {cat}', flush=True)

        # List test images manually
        test_items = []
        test_dir = os.path.join(DATA_ROOT, cat, 'test')
        gt_dir = os.path.join(DATA_ROOT, cat, 'ground_truth')
        if not os.path.isdir(test_dir):
            print(f'  SKIP: no test dir', flush=True)
            continue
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

        # Train with anomalib
        try:
            dm = MVTecAD(root=DATA_ROOT, category=cat,
                        train_batch_size=1, eval_batch_size=1, num_workers=4)
            model = EfficientAd()
            engine = Engine(max_epochs=20, devices=1, accelerator='gpu')
            engine.fit(model=model, datamodule=dm)
            print(f'  Training done', flush=True)
        except Exception as e:
            print(f'  Train failed: {str(e)[:200]}', flush=True)
            continue

        # Dump test maps
        dump_npy(model, cat, test_items)

    print('\n=== EfficientAD MVTec AD done ===', flush=True)
    print(f'Run: python src/eval_seg.py --in_dir {out_dir}', flush=True)


if __name__ == '__main__':
    main()
