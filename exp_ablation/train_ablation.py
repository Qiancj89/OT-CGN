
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
import random
import argparse
from scipy.spatial.distance import directed_hausdorff
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score, 
    f1_score, cohen_kappa_score, hamming_loss
)

from ablation_models import (
    Model_Full, Model_No_BM, Model_No_Unpaired, Model_No_OT, Model_No_GCN,
    Model_No_Ortho, Model_MLP_Control, Model_No_BM_Input, Model_No_Transport,
)

CONFIG = {
    "train_dir": str(DATA_ROOT / 'augmented_dataset' / 'train'),
    "val_dir": str(DATA_ROOT / 'augmented_dataset' / 'val'),
    "csv_path": str(DATA_ROOT / 'advanced_clinical_data.csv'),
    "batch_size": 8, 
    "lr": 4e-5, 
    "epochs": 200,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

NUM_CLASSES_LIST = [4, 2, 2, 2, 2, 2, 2]
CLINICAL_NAMES = ["Internal_Echo", "Morphology", "Boundary", "Solid", "Separation", "Nipple", "Blood_Flow"]

class TruePatientLevelDataset(Dataset):
    def __init__(self, data_dir, csv_path, target_size=(256, 256), max_bag_size=10):
        self.data_dir = data_dir
        self.df = pd.read_csv(csv_path)
        self.target_size = target_size
        self.max_bag = max_bag_size
        
        self.bm_means = self.df[['age', 'menopausal', 'max_diam', 'HE4', 'AFP', 'CEA', 'CA125', 'CA153', 'CA199', 'CA724']].mean().values
        self.bm_stds = self.df[['age', 'menopausal', 'max_diam', 'HE4', 'AFP', 'CEA', 'CA125', 'CA153', 'CA199', 'CA724']].std().values + 1e-8
        self.samples = self._parse_dataset()

    def _parse_dataset(self):
        samples = []
        valid_exts = ('.bmp', '.png', '.jpg', '.jpeg', '.BMP', '.PNG', '.JPG', '.JPEG')
        for root, dirs, files in os.walk(self.data_dir):
            if "Original" in dirs and "Mask" in dirs:
                p_name = os.path.basename(root)
                p_row = self.df[self.df['English_Name'] == p_name]
                if len(p_row) == 0: continue
                
                clin = p_row.iloc[0][CLINICAL_NAMES].values.astype(np.int64)
                bm = (p_row.iloc[0][['age', 'menopausal', 'max_diam', 'HE4', 'AFP', 'CEA', 'CA125', 'CA153', 'CA199', 'CA724']].values.astype(np.float32)-self.bm_means)/self.bm_stds
                mal = np.array([p_row.iloc[0]['Malignant']], dtype=np.float32)
                
                p_orig, p_mask = os.path.join(root, "Original"), os.path.join(root, "Mask")
                all_imgs = [f for f in os.listdir(p_orig) if f.endswith(valid_exts)]
                
                groups = {}
                for f in all_imgs:
                    base = os.path.splitext(f)[0]
                    suffix = "_aug_" + (base.rsplit("_aug_", 1)[1] if "_aug_" in base else "")
                    if suffix not in groups: groups[suffix] = []
                    groups[suffix].append(f)
                    
                for suffix, g_files in groups.items():
                    pc_f, pb_f, bag_fs = None, None, []
                    for f in g_files:
                        if "zy_left" in f.lower(): pc_f = f
                        elif "zy_right" in f.lower(): pb_f = f
                        else: bag_fs.append(f)
                    if pc_f or pb_f: 
                        samples.append({"p_orig": p_orig, "p_mask": p_mask, "pc_f": pc_f, "pb_f": pb_f, "bag_fs": bag_fs, "clin": clin, "bm": bm, "mal": mal, "patient": p_name, "f_name": pc_f if pc_f else pb_f})
        return samples

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        
        def _read_raw_img(f):
            return cv2.imread(os.path.join(s["p_orig"], f)) if f else None
            
        def _read_raw_mask(f):
            if not f: return None
            m_f = f
            if f.lower().startswith("zy_right"):
                for ext in [".bmp", ".png"]:
                    try_f = f.lower().replace("zy_right", "zy_left").replace(".bmp", ext).replace(".png", ext)
                    if os.path.exists(os.path.join(s["p_mask"], os.path.splitext(try_f)[0] + ".png")): 
                        m_f = try_f; break
            p = os.path.join(s["p_mask"], os.path.splitext(m_f)[0] + ".png")
            return cv2.imread(p, 0) if os.path.exists(p) else None

        def process_img_mask(img, mask):
            if img is None:
                return (np.zeros((3, *self.target_size), dtype=np.float32), 
                        np.zeros((1, *self.target_size), dtype=np.float32))
            
            mask = mask if mask is not None else np.zeros(img.shape[:2], dtype=np.uint8)

            img_res = cv2.resize(img, self.target_size)
            mask_res = cv2.resize(mask, self.target_size, interpolation=cv2.INTER_NEAREST)
            
            img_tensor = np.transpose(img_res.astype(np.float32)/255.0, (2, 0, 1))
            mask_tensor = (mask_res.reshape(1, *self.target_size) > 127).astype(np.float32)
            
            return img_tensor, mask_tensor

        raw_pc = _read_raw_img(s["pc_f"])
        raw_pb = _read_raw_img(s["pb_f"])
        raw_mask_main = _read_raw_mask(s["pc_f"] if s["pc_f"] else s["pb_f"])
        
        pc_tensor, m_main = process_img_mask(raw_pc, raw_mask_main)
        pb_tensor, _ = process_img_mask(raw_pb, raw_mask_main)

        b_imgs, b_masks, b_v = [], [], []

        for i in range(self.max_bag):
            if i < len(s["bag_fs"]):
                f = s["bag_fs"][i]
                raw_u = _read_raw_img(f)
                raw_m = _read_raw_mask(f)
                
                u_tensor, u_m_tensor = process_img_mask(raw_u, raw_m)
                
                b_imgs.append(u_tensor)
                b_masks.append(u_m_tensor)
                b_v.append(1.0)
            else:
                b_imgs.append(np.zeros((3, *self.target_size), dtype=np.float32))
                b_masks.append(np.zeros((1, *self.target_size), dtype=np.float32))
                b_v.append(0.0)

        return {
            "pb": torch.from_numpy(pb_tensor).float(), 
            "pc": torch.from_numpy(pc_tensor).float(),
            "mask_main": torch.from_numpy(m_main).float(),
            "ubs": torch.from_numpy(np.stack(b_imgs)).float(), 
            "uv": torch.from_numpy(np.array(b_v)).float(),
            "ubs_masks": torch.from_numpy(np.stack(b_masks)).float(),
            "clin": torch.from_numpy(s["clin"]).long(), 
            "bm": torch.from_numpy(s["bm"]).float(),
            "mal": torch.from_numpy(s["mal"]).float(), 
            "p_name": s["patient"], 
            "f_name": s["pc_f"] if s["pc_f"] else (s["pb_f"] if s["pb_f"] else "unknown")
        }

def dice_loss(pred, target):
    p = torch.sigmoid(pred); inter = (p * target).sum(dim=(-2, -1)); union = p.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1))
    return 1. - ((2. * inter + 1e-5) / (union + 1e-5)).mean()

def calculate_segmentation_metrics(pred, gt):
    pred, gt = (pred > 0.5).astype(np.uint8), (gt > 0.5).astype(np.uint8)
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    p_sum, g_sum = float(pred.sum()), float(gt.sum())
    dsc = (2 * inter) / (p_sum + g_sum) if (p_sum + g_sum) > 0 else 1.0
    iou = inter / union if union > 0 else 1.0
    p_c, g_c = np.argwhere(pred), np.argwhere(gt)
    if len(p_c) > 0 and len(g_c) > 0: hd = max(directed_hausdorff(p_c, g_c)[0], directed_hausdorff(g_c, p_c)[0])
    else: hd = 0.0 if len(p_c) == 0 and len(g_c) == 0 else 362.0
    return {"DSC": dsc, "IoU": iou, "HD": hd, "VOE": 100*(1-iou), "RVD": 100*(p_sum-g_sum)/g_sum if g_sum>0 else 0, "PA": (pred==gt).mean()}

def evaluate_patient_level(df_records, has_concepts=True):
    avg_seg = df_records[["DSC", "IoU", "HD", "VOE", "RVD", "PA"]].mean().to_dict()
    agg_funcs = {"Mal_Prob": "mean", "Mal_GT": "first"}
    
    if has_concepts:
        for c_idx, num_c in enumerate(NUM_CLASSES_LIST):
            agg_funcs[f"C{c_idx}_GT"] = "first"
            for i in range(num_c): agg_funcs[f"C{c_idx}_Prob_{i}"] = "mean"
            
    df_patient = df_records.groupby("Patient").agg(agg_funcs).reset_index()
    y_true_mal = df_patient["Mal_GT"].values
    y_prob_mal = df_patient["Mal_Prob"].values
    
    y_pred_mal = (y_prob_mal > 0.5).astype(int)
    
    cls_metrics = {
        "AUC": roc_auc_score(y_true_mal, y_prob_mal) if len(np.unique(y_true_mal)) > 1 else 0.0,
        "Accuracy": accuracy_score(y_true_mal, y_pred_mal)
    }
    return avg_seg, cls_metrics, df_patient

def _load_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def train(model_type, seed=42, epochs=None, save_root=None, resume=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if epochs is not None:
        CONFIG["epochs"] = epochs
    if save_root:
        save_dir = os.path.join(save_root, f"{model_type}_seed{seed}")
    else:
        save_dir = str(CODE_ROOT / f'ablation_{model_type}')
    os.makedirs(save_dir, exist_ok=True)
    log_path = os.path.join(save_dir, "train.log")
    
    def log(msg):
        with open(log_path, "a", encoding='utf-8') as f: f.write(f"[{datetime.datetime.now()}] {msg}\n")
        print(msg)

    log(f"--- Starting Ablation Training for [{model_type}] ---")
    
    if model_type == "Full": model = Model_Full().to(CONFIG["device"])
    elif model_type == "No_BM": model = Model_No_BM().to(CONFIG["device"])
    elif model_type == "No_Unpaired": model = Model_No_Unpaired().to(CONFIG["device"])
    elif model_type == "No_OT": model = Model_No_OT().to(CONFIG["device"])
    elif model_type == "No_GCN": model = Model_No_GCN().to(CONFIG["device"])
    elif model_type == "No_Ortho": model = Model_No_Ortho().to(CONFIG["device"])
    elif model_type == "MLP_Control": model = Model_MLP_Control().to(CONFIG["device"])
    elif model_type == "No_BM_Input": model = Model_No_BM_Input().to(CONFIG["device"])
    elif model_type == "No_Transport": model = Model_No_Transport().to(CONFIG["device"])
    else: raise ValueError("Invalid Model Type!")

    train_ds, val_ds = TruePatientLevelDataset(CONFIG["train_dir"], CONFIG["csv_path"]), TruePatientLevelDataset(CONFIG["val_dir"], CONFIG["csv_path"])
    m_labels = [s["mal"][0] for s in train_ds.samples]
    sampler = WeightedRandomSampler(torch.from_numpy(np.array([(1./np.bincount(np.array(m_labels).astype(int)))[int(t)] for t in m_labels])).type('torch.DoubleTensor'), len(m_labels))
    train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], sampler=sampler, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, pin_memory=True)
    
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=3e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG["epochs"])
    scaler = torch.amp.GradScaler('cuda')
    criterion_mal = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.0]).to(CONFIG["device"]))
    criterion_c = nn.CrossEntropyLoss(label_smoothing=0.1)

    best_combined = 0.0
    start_epoch = 0
    latest_ckpt = os.path.join(save_dir, "latest_checkpoint.pth")

    if resume:
        if os.path.exists(latest_ckpt):
            checkpoint = _load_checkpoint(latest_ckpt)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if "scheduler_state_dict" in checkpoint:
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            if "scaler_state_dict" in checkpoint:
                scaler.load_state_dict(checkpoint["scaler_state_dict"])
            best_combined = checkpoint.get("best_combined", 0.0)
            start_epoch = checkpoint.get("epoch", 0)
            if "python_random_state" in checkpoint:
                random.setstate(checkpoint["python_random_state"])
            if "numpy_random_state" in checkpoint:
                np.random.set_state(checkpoint["numpy_random_state"])
            if "torch_random_state" in checkpoint:
                torch.set_rng_state(checkpoint["torch_random_state"])
            if torch.cuda.is_available() and "cuda_random_state_all" in checkpoint:
                torch.cuda.set_rng_state_all(checkpoint["cuda_random_state_all"])
            log(f"Resumed from {latest_ckpt}; next epoch is {start_epoch + 1}.")
        else:
            best_ckpt = os.path.join(save_dir, "best_combined_model.pth")
            if os.path.exists(best_ckpt):
                log("Resume requested, but no latest_checkpoint.pth was found. best_combined_model.pth exists, so this run is treated as completed and skipped.")
                return
            log("Resume requested, but no latest_checkpoint.pth was found. Starting from epoch 1.")

    if start_epoch >= CONFIG["epochs"]:
        log(f"Checkpoint already reached {start_epoch} epochs; nothing to train for requested epochs={CONFIG['epochs']}.")
        return

    for epoch in range(start_epoch, CONFIG["epochs"]):
        model.train(); t_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        for batch in pbar:
            pb, pc, m_gt = batch["pb"].to(CONFIG["device"]), batch["pc"].to(CONFIG["device"]), batch["mask_main"].to(CONFIG["device"])
            ubs, ubs_m, uv = batch["ubs"].to(CONFIG["device"]), batch["ubs_masks"].to(CONFIG["device"]), batch["uv"].to(CONFIG["device"])
            bm, ml, cl = batch["bm"].to(CONFIG["device"]), batch["mal"].to(CONFIG["device"]), batch["clin"].to(CONFIG["device"])
            
            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                m_pd, bag_pd, o_loss, c_pds, mal_pd = model(pb, pc, ubs, uv, bm)
                
                l_seg = dice_loss(m_pd, m_gt) + F.binary_cross_entropy_with_logits(m_pd, m_gt)
                l_mal = criterion_mal(mal_pd.squeeze(), ml.squeeze())
                
                l_bag = dice_loss(bag_pd.view(-1, 1, 256, 256), ubs_m.view(-1, 1, 256, 256)) if (bag_pd is not None and uv.sum() > 0) else 0.0
                
                l_c = sum([criterion_c(p, cl[:, i]) for i, p in enumerate(c_pds)]) / 7 if c_pds is not None else 0.0
                
                loss = 1.0 * l_seg + 0.5 * l_bag + 2.0 * l_mal + 1.0 * l_c + 0.05 * o_loss
            
            if torch.isnan(loss):
                optimizer.zero_grad()
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer); scaler.update(); t_loss += loss.item()

        scheduler.step()
        
        model.eval()
        val_records = []
        with torch.no_grad():
            for batch in val_loader:
                pb, pc, m_gt = batch["pb"].to(CONFIG["device"]), batch["pc"].to(CONFIG["device"]), batch["mask_main"].to(CONFIG["device"])
                ubs, uv, bm = batch["ubs"].to(CONFIG["device"]), batch["uv"].to(CONFIG["device"]), batch["bm"].to(CONFIG["device"])
                
                m_pd, _, _, c_pds, mal_pd = model(pb, pc, ubs, uv, bm)
                
                p_np = torch.sigmoid(m_pd[0,0]).cpu().numpy()
                g_np = m_gt[0,0].cpu().numpy()
                seg_scores = calculate_segmentation_metrics(p_np, g_np)
                
                rec = {
                    "Patient": batch["p_name"][0], "File": batch["f_name"][0],
                    "Mal_Prob": torch.sigmoid(mal_pd).item(), "Mal_GT": batch["mal"].item()
                }
                rec.update(seg_scores)
                
                if c_pds is not None:
                    for c_idx, num_c in enumerate(NUM_CLASSES_LIST):
                        prob_c = F.softmax(c_pds[c_idx], dim=1).cpu().numpy()[0]
                        for i in range(num_c): rec[f"C{c_idx}_Prob_{i}"] = prob_c[i]
                        rec[f"C{c_idx}_GT"] = batch["clin"][0, c_idx].item()
                val_records.append(rec)
                
        df_records = pd.DataFrame(val_records)
        avg_seg, cls_metrics, df_patient = evaluate_patient_level(df_records, has_concepts=(model_type != "No_GCN"))
        
        cur_auc, avg_dsc = cls_metrics["AUC"], avg_seg["DSC"]
        cur_combined = (cur_auc + avg_dsc) / 2.0
        
        log(f"Epoch {epoch+1} - Loss {t_loss/len(train_loader):.4f} | DSC: {avg_dsc:.4f} | AUC: {cur_auc:.4f} | Acc: {cls_metrics['Accuracy']:.4f}")
        
        if cur_combined > best_combined:
            best_combined = cur_combined
            torch.save(model.state_dict(), os.path.join(save_dir, "best_combined_model.pth"))
            df_patient.to_csv(os.path.join(save_dir, "best_patient_level_results.csv"), index=False)

        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_combined": best_combined,
            "python_random_state": random.getstate(),
            "numpy_random_state": np.random.get_state(),
            "torch_random_state": torch.get_rng_state(),
            "cuda_random_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }, latest_ckpt)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ablation Study Runner")
    parser.add_argument("--model", type=str, required=True, choices=["Full", "No_BM", "No_Unpaired", "No_OT", "No_GCN", "No_Ortho", "MLP_Control", "No_BM_Input", "No_Transport"], help="Select the ablation model to train")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--save-root", type=str, default=None)
    parser.add_argument("--resume", action="store_true", help="Resume from latest_checkpoint.pth in the run output directory")
    args = parser.parse_args()
    
    train(args.model, seed=args.seed, epochs=args.epochs, save_root=args.save_root, resume=args.resume)
