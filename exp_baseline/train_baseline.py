
import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[1]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT

import os
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler, Dataset
from tqdm import tqdm
import numpy as np
import pandas as pd
import datetime
import argparse
import sys
import random
from sklearn.metrics import roc_auc_score, accuracy_score

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from baseline_models import (Standard_UNet, ResNet50_MultiModal, DenseNet121_MultiModal, 
                             UNetPlusPlus, MTL_ConvNeXt_Vanilla, FusionTransformer,
                             nnUNet_2D_Core, TransUNet_Lite, SwinUNet_Core)

CONFIG = {
    "train_dir": str(DATA_ROOT / 'augmented_dataset' / 'train'),
    "val_dir": str(DATA_ROOT / 'augmented_dataset' / 'val'),
    "csv_path": str(DATA_ROOT / 'advanced_clinical_data.csv'),
    "batch_size": 8, "lr": 1e-4, "epochs": 100,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

class TruePatientLevelDataset(Dataset):
    def __init__(self, data_dir, csv_path, target_size=(256, 256), max_bag_size=10):
        self.data_dir, self.df = data_dir, pd.read_csv(csv_path)
        self.target_size, self.max_bag = target_size, max_bag_size
        self.bm_means = self.df[['age', 'menopausal', 'max_diam', 'HE4', 'AFP', 'CEA', 'CA125', 'CA153', 'CA199', 'CA724']].mean().values
        self.bm_stds = self.df[['age', 'menopausal', 'max_diam', 'HE4', 'AFP', 'CEA', 'CA125', 'CA153', 'CA199', 'CA724']].std().values + 1e-8
        self.samples = self._parse_dataset()

    def _parse_dataset(self):
        samples = []
        valid_exts = ('.bmp', '.png', '.jpg', '.jpeg', '.BMP', '.PNG', '.JPG', '.JPEG')
        for root, dirs, files in os.walk(self.data_dir):
            if "Original" in dirs and "Mask" in dirs:
                p_name = os.path.basename(root); p_row = self.df[self.df['English_Name'] == p_name]
                if len(p_row) == 0: continue
                clin, bm = p_row.iloc[0][['Internal_Echo', 'Morphology', 'Boundary', 'Solid', 'Separation', 'Nipple', 'Blood_Flow']].values.astype(np.int64), (p_row.iloc[0][['age', 'menopausal', 'max_diam', 'HE4', 'AFP', 'CEA', 'CA125', 'CA153', 'CA199', 'CA724']].values.astype(np.float32)-self.bm_means)/self.bm_stds
                mal = np.array([p_row.iloc[0]['Malignant']], dtype=np.float32)
                p_orig, p_mask = os.path.join(root, "Original"), os.path.join(root, "Mask")
                all_imgs = [f for f in os.listdir(p_orig) if f.endswith(valid_exts)]
                groups = {}
                for f in all_imgs:
                    base = os.path.splitext(f)[0]; suffix = "_aug_" + (base.rsplit("_aug_", 1)[1] if "_aug_" in base else "")
                    if suffix not in groups: groups[suffix] = []
                    groups[suffix].append(f)
                for suffix, g_files in groups.items():
                    pc_f, pb_f, bag_fs = None, None, []
                    for f in g_files:
                        if "zy_left" in f.lower(): pc_f = f
                        elif "zy_right" in f.lower(): pb_f = f
                        else: bag_fs.append(f)
                    if pc_f or pb_f: samples.append({"p_orig": p_orig, "p_mask": p_mask, "pc_f": pc_f, "pb_f": pb_f, "bag_fs": bag_fs, "clin": clin, "bm": bm, "mal": mal, "patient": p_name})
        return samples

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        def r_img(f): return np.transpose(cv2.resize(cv2.imread(os.path.join(s["p_orig"], f)), self.target_size).astype(np.float32)/255.0, (2,0,1)) if f else None
        def r_mask(f):
            if not f: return np.zeros((1, *self.target_size), dtype=np.float32)
            m_f = f
            if f.lower().startswith("zy_right"):
                for ext in [".bmp", ".png"]:
                    try_f = f.lower().replace("zy_right", "zy_left").replace(".bmp", ext).replace(".png", ext)
                    if os.path.exists(os.path.join(s["p_mask"], os.path.splitext(try_f)[0] + ".png")): m_f = try_f; break
            p = os.path.join(s["p_mask"], os.path.splitext(m_f)[0] + ".png")
            if not os.path.exists(p): return np.zeros((1, *self.target_size), dtype=np.float32)
            return (cv2.resize(cv2.imread(p, 0), self.target_size, interpolation=cv2.INTER_NEAREST).reshape(1, *self.target_size) > 127).astype(np.float32)
        pc, pb = r_img(s["pc_f"]), r_img(s["pb_f"])
        if pc is None: pc = pb if pb is not None else np.zeros((3, *self.target_size), dtype=np.float32)
        if pb is None: pb = np.zeros_like(pc)
        m_main = r_mask(s["pc_f"] if s["pc_f"] else s["pb_f"])
        b_imgs, b_v = [], []
        for i in range(self.max_bag):
            if i < len(s["bag_fs"]): b_imgs.append(r_img(s["bag_fs"][i])); b_v.append(1.0)
            else: b_imgs.append(np.zeros((3, *self.target_size), dtype=np.float32)); b_v.append(0.0)
        return {"pb": torch.from_numpy(pb).float(), "pc": torch.from_numpy(pc).float(), "mask_main": torch.from_numpy(m_main).float(), "ubs": torch.from_numpy(np.stack(b_imgs)).float(), "uv": torch.from_numpy(np.array(b_v)).float(), "clin": torch.from_numpy(s["clin"]).long(), "bm": torch.from_numpy(s["bm"]).float(), "mal": torch.from_numpy(s["mal"]).float(), "p_name": s["patient"]}

def log(msg, log_path):
    with open(log_path, "a") as f: f.write(f"[{datetime.datetime.now()}] {msg}\n")
    print(msg)

def dice_loss(pred, target):
    p = torch.sigmoid(pred); inter = (p * target).sum(dim=(-2, -1)); union = p.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1))
    return 1. - ((2. * inter + 1e-5) / (union + 1e-5)).mean()

def train(model_name):
    save_dir = os.path.join(str(CODE_ROOT / 'exp_baseline'), f"checkpoints_{model_name}")
    log_path = os.path.join(save_dir, "train.log"); os.makedirs(save_dir, exist_ok=True)
    log(f"Starting High-Efficiency Baseline training: {model_name}", log_path)
    
    train_ds, val_ds = TruePatientLevelDataset(CONFIG["train_dir"], CONFIG["csv_path"]), TruePatientLevelDataset(CONFIG["val_dir"], CONFIG["csv_path"])
    m_labels = [s["mal"][0] for s in train_ds.samples]
    sampler = WeightedRandomSampler(torch.from_numpy(np.array([(1./np.bincount(np.array(m_labels).astype(int)))[int(t)] for t in m_labels])).type('torch.DoubleTensor'), len(m_labels))
    train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], sampler=sampler, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=CONFIG["batch_size"], shuffle=False, pin_memory=True)
    
    models = {"UNet": (Standard_UNet, "seg"), "ResNet50": (ResNet50_MultiModal, "cls"), "DenseNet121": (DenseNet121_MultiModal, "cls"), "UNetPlusPlus": (UNetPlusPlus, "seg"), "nnUNet": (nnUNet_2D_Core, "seg"), "TransUNet": (TransUNet_Lite, "seg"), "SwinUNet": (SwinUNet_Core, "seg"), "FusionTransformer": (FusionTransformer, "cls"), "MTL_Vanilla": (MTL_ConvNeXt_Vanilla, "mtl")}
    model_class, task = models[model_name]; model = model_class().to(CONFIG["device"])

    optimizer = optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG["epochs"])
    scaler = torch.amp.GradScaler('cuda')
    criterion_cls = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.5]).to(CONFIG["device"]))
    
    best_dice, best_auc, best_acc, best_combined = 0.0, 0.0, 0.0, 0.0
    for epoch in range(CONFIG["epochs"]):
        model.train(); total_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            pb, pc, pcm = batch["pb"].to(CONFIG["device"]), batch["pc"].to(CONFIG["device"]), batch["mask_main"].to(CONFIG["device"])
            ubs, uv, bm, ml = batch["ubs"].to(CONFIG["device"]), batch["uv"].to(CONFIG["device"]), batch["bm"].to(CONFIG["device"]), batch["mal"].to(CONFIG["device"])
            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                out = model(pb, pc, ubs, uv, bm)
                if task == "cls": loss = criterion_cls(out.squeeze(), ml.squeeze())
                elif task == "seg": loss = dice_loss(out, pcm) + F.binary_cross_entropy_with_logits(out, pcm)
                else: 
                    c_o, s_o = out; loss = criterion_cls(c_o.squeeze(), ml.squeeze()) + dice_loss(s_o, pcm) + F.binary_cross_entropy_with_logits(s_o, pcm)
            
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update(); total_loss += loss.item()
            
        scheduler.step(); model.eval(); v_dices, v_scores, v_gts = [], [], []
        with torch.no_grad():
            for batch in val_loader:
                pb, pc, pcm = batch["pb"].to(CONFIG["device"]), batch["pc"].to(CONFIG["device"]), batch["mask_main"].to(CONFIG["device"])
                ubs, uv, bm, ml = batch["ubs"].to(CONFIG["device"]), batch["uv"].to(CONFIG["device"]), batch["bm"].to(CONFIG["device"]), batch["mal"].to(CONFIG["device"])
                out = model(pb, pc, ubs, uv, bm)
                if task == "cls": 
                    score = torch.sigmoid(out).cpu().numpy().flatten(); v_scores.extend(score); v_gts.extend(ml.cpu().numpy().flatten())
                elif task == "seg": 
                    p_m = (torch.sigmoid(out) > 0.5).float(); v_dices.append(((2.*(p_m*pcm).sum(dim=(-2,-1))+1e-5)/(p_m.sum(dim=(-2,-1))+pcm.sum(dim=(-2,-1))+1e-5)).mean().item())
                else:
                    c_o, s_o = out; score = torch.sigmoid(c_o).cpu().numpy().flatten(); v_scores.extend(score); v_gts.extend(ml.cpu().numpy().flatten())
                    p_m = (torch.sigmoid(s_o) > 0.5).float(); v_dices.append(((2.*(p_m*pcm).sum(dim=(-2,-1))+1e-5)/(p_m.sum(dim=(-2,-1))+pcm.sum(dim=(-2,-1))+1e-5)).mean().item())

        res_msg = f"Epoch {epoch+1} - Loss: {total_loss/len(train_loader):.4f}"
        if task in ["cls", "mtl"]:
            cur_auc = roc_auc_score(v_gts, v_scores); cur_acc = accuracy_score(v_gts, (np.array(v_scores)>0.5).astype(int))
            cur_comb = (cur_auc + cur_acc) / 2.0
            res_msg += f", Acc: {cur_acc:.4f}, AUC: {cur_auc:.4f}"
            if cur_auc > best_auc: best_auc = cur_auc; torch.save(model.state_dict(), os.path.join(save_dir, "best_auc_model.pth"))
            if cur_acc > best_acc: best_acc = cur_acc; torch.save(model.state_dict(), os.path.join(save_dir, "best_acc_model.pth"))
            if cur_comb > best_combined: best_combined = cur_comb; torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pth"))
        if task in ["seg", "mtl"]:
            avg_dice = np.mean(v_dices); res_msg += f", Dice: {avg_dice:.4f}"
            if avg_dice > best_dice: best_dice = avg_dice; torch.save(model.state_dict(), os.path.join(save_dir, "best_seg_model.pth"))
            if task == "seg": torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pth"))
        log(res_msg, log_path)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--model", type=str, required=True); args = parser.parse_args(); train(args.model)
