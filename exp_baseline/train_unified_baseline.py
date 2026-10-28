
import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[1]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT

import os
import hashlib
import random
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import numpy as np
import pandas as pd
import argparse
import time
from sklearn.metrics import roc_auc_score, accuracy_score

from unified_baseline_models import (
    SingleModal_Baseline, ABMIL_Baseline, TransMIL_Baseline,
    Fusion_GCN_Baseline, MTANet_Baseline, ACSNet_Baseline,
    NMTNet_Baseline, RMTLNet_Baseline, SAM_MTL_Baseline
)

torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

CONFIG = {
    "train_dir": str(DATA_ROOT / 'augmented_dataset' / 'train'),
    "val_dir": str(DATA_ROOT / 'augmented_dataset' / 'val'),
    "csv_path": str(DATA_ROOT / 'advanced_clinical_data.csv'),
    "batch_size": 8, 
    "lr": 1e-4, 
    "epochs": 100,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

class TruePatientLevelDataset(Dataset):
    def __init__(self, data_dir, csv_path, target_size=(256, 256)):
        self.data_dir = data_dir
        self.df = pd.read_csv(csv_path)
        self.target_size = target_size
        self.samples = self._parse_dataset()

    def _parse_dataset(self):
        samples = []
        valid_exts = ('.bmp', '.png', '.jpg', '.jpeg')
        
        for mal_status in os.listdir(self.data_dir):
            mal_dir = os.path.join(self.data_dir, mal_status)
            if not os.path.isdir(mal_dir): continue
            
            for p_name in os.listdir(mal_dir):
                p_dir = os.path.join(mal_dir, p_name)
                p_row = self.df[self.df['English_Name'] == p_name]
                if not os.path.isdir(p_dir) or len(p_row) == 0: continue
                
                clin = p_row.iloc[0][['Internal_Echo','Morphology','Boundary','Solid','Separation','Nipple','Blood_Flow']].values.astype(np.int64)
                bm = p_row.iloc[0][['age','menopausal','max_diam','HE4','AFP','CEA','CA125','CA153','CA199','CA724']].values.astype(np.float32)
                mal = np.array([p_row.iloc[0]['Malignant']], dtype=np.float32)
                
                p_orig, p_mask = os.path.join(p_dir, "Original"), os.path.join(p_dir, "Mask")
                all_imgs = [f for f in os.listdir(p_orig) if f.endswith(valid_exts)]
                
                for target_f in all_imgs:
                    pb_f = None
                    if "zy_left" in target_f.lower(): 
                        for f in all_imgs:
                            if "zy_right" in f.lower(): pb_f = f; break
                    elif "zy_right" in target_f.lower():
                        for f in all_imgs:
                            if "zy_left" in f.lower(): pb_f = f; break
                    
                    bag_fs = [f for f in all_imgs if f != target_f and f != pb_f]
                    mask_f = pb_f if "zy_right" in target_f.lower() and pb_f else target_f
                    samples.append({"p_orig": p_orig, "p_mask": p_mask, "pc_f": target_f, "pb_f": pb_f, "mask_f": mask_f, "bag_fs": bag_fs, "clin": clin, "bm": bm, "mal": mal})
        return samples

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        def r_img(f): 
            if not f: return None
            img = cv2.imread(os.path.join(s["p_orig"], f))
            return np.transpose(cv2.resize(img, self.target_size).astype(np.float32)/255.0, (2,0,1)) if img is not None else None
        def r_mask(f):
            p = os.path.join(s["p_mask"], os.path.splitext(f)[0] + ".png")
            mask = cv2.imread(p, 0) if os.path.exists(p) else np.zeros(self.target_size)
            return (cv2.resize(mask, self.target_size, interpolation=cv2.INTER_NEAREST).reshape(1, *self.target_size) > 127).astype(np.float32)
        
        pc, pb = r_img(s["pc_f"]), r_img(s["pb_f"])
        if pb is None: pb = np.zeros_like(pc)
        m_gt = r_mask(s["mask_f"])
        
        ubs, uv = [], []
        for i in range(10): # Max bag size
            if i < len(s["bag_fs"]): ubs.append(r_img(s["bag_fs"][i])); uv.append(1.0)
            else: ubs.append(np.zeros_like(pc)); uv.append(0.0)
            
        return (torch.from_numpy(pb).float(), torch.from_numpy(pc).float(), 
                torch.from_numpy(np.stack(ubs)).float(), torch.from_numpy(np.array(uv)).float(), 
                torch.from_numpy(s["bm"]).float(), torch.from_numpy(s["mal"]).float(), 
                torch.from_numpy(m_gt).float(), torch.from_numpy(s["clin"]).long())

def validate(model, val_loader, task, device, use_amp=True):
    model.eval()
    val_loss_tot = 0
    all_mal_true, all_mal_probs = [], []
    total_dice = 0
    seg_count = 0
    
    with torch.no_grad():
        for batch_index, (pb, pc, ubs, uv, bm, mal, m_gt, clin) in enumerate(val_loader):
            pb, pc, ubs, uv, bm, mal, m_gt = pb.to(device), pc.to(device), ubs.to(device), uv.to(device), bm.to(device), mal.to(device), m_gt.to(device)
            clin = clin.to(device)
            
            with torch.amp.autocast('cuda', enabled=use_amp):
                if task == 'cls_only':
                    _, mal_pred = model(pb, pc, ubs, uv, bm)
                    seg_out = None
                elif task == 'fusion':
                    seg_out, _, _, mal_pred = model(pb, pc, ubs, uv, bm)
                elif task == 'mtl':
                    seg_out, mal_pred = model(pb, pc, ubs, uv, bm)
                    
            if not torch.isfinite(mal_pred).all():
                raise FloatingPointError(f"Non-finite validation logits in batch {batch_index}")
            if seg_out is not None and not torch.isfinite(seg_out).all():
                raise FloatingPointError(f"Non-finite validation segmentation in batch {batch_index}")
            mal_prob = torch.sigmoid(mal_pred).cpu().numpy()
            all_mal_probs.extend(mal_prob)
            all_mal_true.extend(mal.cpu().numpy())
            
            if seg_out is not None:
                p_m = (torch.sigmoid(seg_out) > 0.5).float()
                intersection = (p_m * m_gt).sum(dim=(2, 3))
                union = p_m.sum(dim=(2, 3)) + m_gt.sum(dim=(2, 3))
                dice = (2. * intersection + 1e-5) / (union + 1e-5)
                total_dice += dice.mean().item()
                seg_count += 1

    v_auc = roc_auc_score(all_mal_true, all_mal_probs) if len(np.unique(all_mal_true)) > 1 else 0.5
    v_acc = accuracy_score(all_mal_true, (np.array(all_mal_probs) > 0.5).astype(int))
    v_dice = total_dice / seg_count if seg_count > 0 else 0.0

    return v_acc, v_auc, v_dice

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='MTANet', 
                        choices=['B_Baseline', 'CEUS_Baseline', 'ABMIL', 'TransMIL', 
                                 'EarlyFusion', 'LateFusion', 'MTANet', 'ACSNet', 
                                 'NMTNet', 'RMTLNet', 'SAM_MTL'])
    parser.add_argument('--full-precision', action='store_true',
                        help='Use FP32 for the numerically unstable LateFusion run')
    parser.add_argument('--resume', action='store_true',
                        help='Resume LateFusion from its full optimizer checkpoint')
    args = parser.parse_args()
    if (args.full_precision or args.resume) and args.model != 'LateFusion':
        parser.error('--full-precision and --resume are supported only for LateFusion')
    if args.resume and not args.full_precision:
        parser.error('--resume requires --full-precision for LateFusion')

    device = CONFIG["device"]
    save_dir = str(CODE_ROOT / "exp_baseline" / f"checkpoints_{args.model}")
    os.makedirs(save_dir, exist_ok=True)

    num_classes_list = [4, 2, 2, 2, 2, 2, 2] 

    MODELS = {
        'B_Baseline': (SingleModal_Baseline, {'num_classes_list': num_classes_list, 'modality': 'B'}, 'cls_only'),
        'CEUS_Baseline': (SingleModal_Baseline, {'num_classes_list': num_classes_list, 'modality': 'CEUS'}, 'cls_only'),
        'ABMIL': (ABMIL_Baseline, {'num_classes_list': num_classes_list}, 'cls_only'),
        'TransMIL': (TransMIL_Baseline, {'num_classes_list': num_classes_list}, 'cls_only'),
        'EarlyFusion': (Fusion_GCN_Baseline, {'num_classes_list': num_classes_list, 'fusion_type': 'early'}, 'fusion'),
        'LateFusion': (Fusion_GCN_Baseline, {'num_classes_list': num_classes_list, 'fusion_type': 'late'}, 'fusion'),
        'MTANet': (MTANet_Baseline, {}, 'mtl'),
        'ACSNet': (ACSNet_Baseline, {}, 'mtl'),
        'NMTNet': (NMTNet_Baseline, {}, 'mtl'),
        'RMTLNet': (RMTLNet_Baseline, {}, 'mtl'),
        'SAM_MTL': (SAM_MTL_Baseline, {}, 'mtl')
    }

    model_class, kwargs, task = MODELS[args.model]
    model = model_class(**kwargs).to(device)
    print(f"[*] Successfully instantiated {args.model} (Task type: {task})")
    
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=not args.full_precision)
    
    criterion_bce = nn.BCEWithLogitsLoss()
    criterion_ce = nn.CrossEntropyLoss()

    train_ds = TruePatientLevelDataset(CONFIG["train_dir"], CONFIG["csv_path"])
    val_ds = TruePatientLevelDataset(CONFIG["val_dir"], CONFIG["csv_path"])
    micro_batch_size = CONFIG["batch_size"] // 2 if args.full_precision else CONFIG["batch_size"]
    accumulation_steps = 2 if args.full_precision else 1
    train_loader = DataLoader(train_ds, batch_size=micro_batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=CONFIG["batch_size"]//2, shuffle=False, num_workers=4)

    best_auc, best_dice = 0.0, 0.0
    EPOCHS = CONFIG["epochs"]
    start_epoch = 1
    latest_path = os.path.join(save_dir, 'latest_checkpoint.pth')
    with open(CONFIG['csv_path'], 'rb') as clinical_stream:
        clinical_sha256 = hashlib.sha256(clinical_stream.read()).hexdigest()

    if args.resume:
        if os.path.exists(latest_path):
            checkpoint = torch.load(latest_path, map_location='cpu', weights_only=False)
            if checkpoint['clinical_sha256'] != clinical_sha256 or checkpoint['precision'] != 'fp32':
                raise ValueError('LateFusion checkpoint has incompatible clinical data or precision')
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
            best_auc, best_dice = checkpoint['best_auc'], checkpoint['best_dice']
            start_epoch = checkpoint['epoch'] + 1
            random.setstate(checkpoint['python_random_state'])
            np.random.set_state(checkpoint['numpy_random_state'])
            torch.set_rng_state(checkpoint['torch_random_state'])
            if torch.cuda.is_available():
                torch.cuda.set_rng_state_all(checkpoint['cuda_random_state_all'])
            print(f'LateFusion resumed from epoch {checkpoint["epoch"]}')
        elif any(os.path.exists(os.path.join(save_dir, name)) for name in
                 ('last_model.pth', 'best_auc_model.pth', 'best_dice_model.pth')):
            raise RuntimeError('Partial legacy LateFusion weights exist without an optimizer checkpoint; archive them before FP32 retraining')

    for epoch in range(start_epoch, EPOCHS + 1):
        model.train()
        total_loss = 0
        
        for batch_index, (pb, pc, ubs, uv, bm, mal, m_gt, clin) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")):
            pb, pc, ubs, uv, bm, mal, m_gt = pb.to(device), pc.to(device), ubs.to(device), uv.to(device), bm.to(device), mal.to(device), m_gt.to(device)
            clin = clin.to(device)
            if batch_index % accumulation_steps == 0:
                optimizer.zero_grad()
            
            with torch.amp.autocast('cuda', enabled=not args.full_precision):
                if task == 'cls_only':
                    concept_preds, mal_pred = model(pb, pc, ubs, uv, bm)
                    loss_concept = sum([criterion_ce(concept_preds[i], clin[:, i]) for i in range(7)])
                    loss_mal = criterion_bce(mal_pred, mal)
                    loss = 0.5 * loss_concept + 0.5 * loss_mal
                    
                elif task == 'fusion':
                    seg_main, _, concept_preds, mal_pred = model(pb, pc, ubs, uv, bm)
                    loss_seg = criterion_bce(seg_main, m_gt)
                    loss_concept = sum([criterion_ce(concept_preds[i], clin[:, i]) for i in range(7)])
                    loss_mal = criterion_bce(mal_pred, mal)
                    loss = 0.4 * loss_seg + 0.3 * loss_concept + 0.3 * loss_mal
                    
                elif task == 'mtl':
                    seg_out, mal_pred = model(pb, pc, ubs, uv, bm)
                    loss_seg = criterion_bce(seg_out, m_gt)
                    loss_mal = criterion_bce(mal_pred, mal)
                    loss = 0.5 * loss_seg + 0.5 * loss_mal
            
            if args.full_precision and not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite LateFusion training loss at epoch {epoch}, batch {batch_index}')
            if args.full_precision:
                group_start = (batch_index // accumulation_steps) * CONFIG["batch_size"]
                group_size = min(CONFIG["batch_size"], len(train_ds) - group_start)
                loss_fraction = pb.size(0) / group_size
            else:
                loss_fraction = 1.0
            scaler.scale(loss * loss_fraction).backward()
            if (batch_index + 1) % accumulation_steps == 0 or batch_index + 1 == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item() * loss_fraction
            
        v_acc, v_auc, v_dice = validate(model, val_loader, task, device,
                                      use_amp=not args.full_precision)
        
        logical_batches = ((len(train_ds) + CONFIG["batch_size"] - 1) // CONFIG["batch_size"]
                           if args.full_precision else len(train_loader))
        log_msg = f"Epoch [{epoch}/{EPOCHS}] Train Loss: {total_loss/logical_batches:.4f} | Val Acc: {v_acc:.4f} | Val AUC: {v_auc:.4f}"
        if task in ['fusion', 'mtl']: log_msg += f" | Val Dice: {v_dice:.4f}"
        print(log_msg)
        
        if v_auc > best_auc:
            best_auc = v_auc
            torch.save(model.state_dict(), os.path.join(save_dir, "best_auc_model.pth"))
        if task in ['fusion', 'mtl'] and v_dice > best_dice:
            best_dice = v_dice
            torch.save(model.state_dict(), os.path.join(save_dir, "best_dice_model.pth"))
            
        torch.save(model.state_dict(), os.path.join(save_dir, "last_model.pth"))
        if args.resume:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'best_auc': best_auc,
                'best_dice': best_dice,
                'clinical_sha256': clinical_sha256,
                'precision': 'fp32',
                'python_random_state': random.getstate(),
                'numpy_random_state': np.random.get_state(),
                'torch_random_state': torch.get_rng_state(),
                'cuda_random_state_all': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            }
            temporary_path = latest_path + '.tmp'
            torch.save(checkpoint, temporary_path)
            os.replace(temporary_path, latest_path)

if __name__ == "__main__":
    main()
