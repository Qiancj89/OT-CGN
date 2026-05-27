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
from sklearn.model_selection import KFold
from scipy.spatial.distance import directed_hausdorff
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score, recall_score, 
    f1_score, cohen_kappa_score, roc_curve, auc
)

from advanced_models import Advanced_CMGC_Net

CONFIG = {
    "train_dir": r"D:\OT3\augmented_dataset\train",
    "val_dir": r"D:\OT3\augmented_dataset\val",
    "test_dir": r"D:\OT3\PreprocessedTestData",
    "csv_path": r"D:\OT3\advanced_model\advanced_clinical_data.csv",
    "test_csv": r"D:\OT3\advanced_model\advanced_test_clinical_data.csv",
    "output_root": r"D:\OT3\advanced_model\exp_kfold",
    
    "start_fold": 1,
    
    "k_folds": 5,
    "batch_size": 8, 
    "lr": 4e-5, 
    "epochs": 200,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

NUM_CLASSES_LIST = [4, 2, 2, 2, 2, 2, 2]
CLINICAL_NAMES = ["Internal_Echo", "Morphology", "Boundary", "Solid", "Separation", "Nipple", "Blood_Flow"]

class TruePatientLevelDataset(Dataset):
    def __init__(self, data_list, csv_path, bm_stats=None, target_size=(256, 256), max_bag_size=10):
        self.df = pd.read_csv(csv_path)
        self.target_size = target_size
        self.max_bag = max_bag_size
        
        if bm_stats is None:
            self.bm_means = self.df[['age', 'menopausal', 'max_diam', 'HE4', 'AFP', 'CEA', 'CA125', 'CA153', 'CA199', 'CA724']].mean().values
            self.bm_stds = self.df[['age', 'menopausal', 'max_diam', 'HE4', 'AFP', 'CEA', 'CA125', 'CA153', 'CA199', 'CA724']].std().values + 1e-8
        else:
            self.bm_means, self.bm_stds = bm_stats
            
        self.samples = data_list

    def get_bm_stats(self):
        return self.bm_means, self.bm_stds

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        
        def r_img(f): 
            if not f: return None
            img = cv2.imread(os.path.join(s["p_orig"], f))
            return np.transpose(cv2.resize(img, self.target_size).astype(np.float32)/255.0, (2,0,1)) if img is not None else None
            
        def r_mask(f):
            if not f: return np.zeros((1, *self.target_size), dtype=np.float32)
            m_f = f
            if f.lower().startswith("zy_right"):
                for ext in [".bmp", ".png"]:
                    try_f = f.lower().replace("zy_right", "zy_left").replace(".bmp", ext).replace(".png", ext)
                    if os.path.exists(os.path.join(s["p_mask"], os.path.splitext(try_f)[0] + ".png")): 
                        m_f = try_f; break
            p = os.path.join(s["p_mask"], os.path.splitext(m_f)[0] + ".png")
            if not os.path.exists(p): return np.zeros((1, *self.target_size), dtype=np.float32)
            mask = cv2.imread(p, 0)
            return (cv2.resize(mask, self.target_size, interpolation=cv2.INTER_NEAREST).reshape(1, *self.target_size) > 127).astype(np.float32)

        pc_tensor, pb_tensor = r_img(s["pc_f"]), r_img(s["pb_f"])
        if pc_tensor is None: pc_tensor = np.zeros((3, *self.target_size), dtype=np.float32)
        if pb_tensor is None: pb_tensor = np.zeros_like(pc_tensor)
        
        m_main = r_mask(s["pc_f"] if s["pc_f"] else s["pb_f"])

        b_imgs, b_masks, b_v = [], [], []
        for i in range(self.max_bag):
            if i < len(s["bag_fs"]):
                b_imgs.append(r_img(s["bag_fs"][i]))
                b_masks.append(r_mask(s["bag_fs"][i]))
                b_v.append(1.0)
            else:
                b_imgs.append(np.zeros((3, *self.target_size), dtype=np.float32))
                b_masks.append(np.zeros((1, *self.target_size), dtype=np.float32))
                b_v.append(0.0)

        bm_raw = s["bm_raw"]
        bm_norm = (bm_raw - self.bm_means) / self.bm_stds

        return {
            "pb": torch.from_numpy(pb_tensor).float(), 
            "pc": torch.from_numpy(pc_tensor).float(),
            "mask_main": torch.from_numpy(m_main).float(),
            "ubs": torch.from_numpy(np.stack(b_imgs)).float(), 
            "uv": torch.from_numpy(np.array(b_v)).float(),
            "ubs_masks": torch.from_numpy(np.stack(b_masks)).float(),
            "clin": torch.from_numpy(s["clin"]).long(), 
            "bm": torch.from_numpy(bm_norm).float(),
            "mal": torch.from_numpy(s["mal"]).float(), 
            "p_name": s["patient"], 
            "f_name": s["pc_f"] if s["pc_f"] else (s["pb_f"] if s["pb_f"] else "unknown")
        }

def parse_directory(data_dir, df):
    samples = []
    valid_exts = ('.bmp', '.png', '.jpg', '.jpeg', '.BMP', '.PNG', '.JPG', '.JPEG')
    for root, dirs, files in os.walk(data_dir):
        if "Original" in dirs and "Mask" in dirs:
            p_name = os.path.basename(root)
            p_row = df[df['English_Name'] == p_name]
            if len(p_row) == 0: continue
            
            clin = p_row.iloc[0][CLINICAL_NAMES].values.astype(np.int64)
            bm_raw = p_row.iloc[0][['age', 'menopausal', 'max_diam', 'HE4', 'AFP', 'CEA', 'CA125', 'CA153', 'CA199', 'CA724']].values.astype(np.float32)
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
                    samples.append({
                        "p_orig": p_orig, "p_mask": p_mask, "pc_f": pc_f, "pb_f": pb_f, 
                        "bag_fs": bag_fs, "clin": clin, "bm_raw": bm_raw, "mal": mal, "patient": p_name
                    })
    return samples

def dice_loss(pred, target):
    p = torch.sigmoid(pred)
    inter = (p * target).sum(dim=(-2, -1))
    union = p.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1))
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
    return {"DSC": dsc, "IoU": iou, "HD": hd, "PA": (pred==gt).mean()}

def log(msg, log_path):
    with open(log_path, "a", encoding='utf-8') as f: f.write(f"[{datetime.datetime.now()}] {msg}\n")
    print(msg)

def run_kfold():
    os.makedirs(CONFIG["output_root"], exist_ok=True)
    overall_log = os.path.join(CONFIG["output_root"], "overall_kfold.log")
    
    df_train = pd.read_csv(CONFIG["csv_path"])
    df_test = pd.read_csv(CONFIG["test_csv"])
    
    log("Parsing Train & Val Pool data...", overall_log)
    pool_samples = parse_directory(CONFIG["train_dir"], df_train) + parse_directory(CONFIG["val_dir"], df_train)
    
    log("Parsing Independent Test data...", overall_log)
    test_samples = parse_directory(CONFIG["test_dir"], df_test)

    patient_names = list(set([s["patient"] for s in pool_samples]))
    kf = KFold(n_splits=CONFIG["k_folds"], shuffle=True, random_state=42)
    
    all_fold_metrics = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(patient_names)):
        fold += 1

        if fold < CONFIG.get("start_fold", 1):
            log(f"\n{'='*20} Skipping Fold {fold} (Already Done) {'='*20}", overall_log)
            pred_path = os.path.join(CONFIG["output_root"], f"Fold_{fold}", "test_predictions.csv")
            if os.path.exists(pred_path):
                t_agg = pd.read_csv(pred_path)
                y_true, y_prob = t_agg["Mal_GT"].values, t_agg["Mal_Prob"].values
                y_pred = (y_prob > 0.5).astype(int)
                
                fold_metrics = {
                    "Fold": fold,
                    "AUC": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0,
                    "Accuracy": accuracy_score(y_true, y_pred),
                    "F1-Score": f1_score(y_true, y_pred, zero_division=0),
                    "Precision": precision_score(y_true, y_pred, zero_division=0),
                    "Recall": recall_score(y_true, y_pred, zero_division=0),
                    "DSC": t_agg["DSC"].mean(),
                    "IoU": t_agg["IoU"].mean(),
                    "HD": t_agg["HD"].mean(),
                    "PA": t_agg["PA"].mean()
                }
                all_fold_metrics.append(fold_metrics)
                log(f"-> Successfully loaded metrics for Fold {fold} from disk.", overall_log)
            else:
                log(f"-> [Warning] Could not find test_predictions.csv for Fold {fold}!", overall_log)
            continue

        fold_dir = os.path.join(CONFIG["output_root"], f"Fold_{fold}")
        os.makedirs(fold_dir, exist_ok=True)
        fold_log = os.path.join(fold_dir, "train.log")
        
        log(f"\n{'='*20} Starting Fold {fold} / {CONFIG['k_folds']} {'='*20}", overall_log)
        
        train_patients = [patient_names[i] for i in train_idx]
        val_patients = [patient_names[i] for i in val_idx]
        
        train_list = [s for s in pool_samples if s["patient"] in train_patients]
        val_list = [s for s in pool_samples if s["patient"] in val_patients]
        
        train_ds = TruePatientLevelDataset(train_list, CONFIG["csv_path"])
        bm_stats = train_ds.get_bm_stats()
        
        val_ds = TruePatientLevelDataset(val_list, CONFIG["csv_path"], bm_stats=bm_stats)
        test_ds = TruePatientLevelDataset(test_samples, CONFIG["test_csv"], bm_stats=bm_stats)

        m_labels = [s["mal"][0] for s in train_ds.samples]
        sampler = WeightedRandomSampler(torch.from_numpy(np.array([(1./np.bincount(np.array(m_labels).astype(int)))[int(t)] for t in m_labels])).type('torch.DoubleTensor'), len(m_labels))
        
        train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], sampler=sampler, num_workers=0, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
        test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)
        
        model = Advanced_CMGC_Net(num_classes_list=NUM_CLASSES_LIST, bm_dim=10).to(CONFIG["device"])
        optimizer = optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=3e-2)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG["epochs"])
        scaler = torch.amp.GradScaler('cuda')
        criterion_mal = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([2.0]).to(CONFIG["device"]))
        criterion_c = nn.CrossEntropyLoss(label_smoothing=0.1)

        best_combined = 0.0
        
        for epoch in range(CONFIG["epochs"]):
            model.train(); t_loss = 0
            for batch in tqdm(train_loader, desc=f"Fold {fold} Epoch {epoch+1}", leave=False):
                pb, pc, m_gt = batch["pb"].to(CONFIG["device"]), batch["pc"].to(CONFIG["device"]), batch["mask_main"].to(CONFIG["device"])
                ubs, ubs_m, uv = batch["ubs"].to(CONFIG["device"]), batch["ubs_masks"].to(CONFIG["device"]), batch["uv"].to(CONFIG["device"])
                bm, ml, cl = batch["bm"].to(CONFIG["device"]), batch["mal"].to(CONFIG["device"]), batch["clin"].to(CONFIG["device"])
                
                optimizer.zero_grad()
                with torch.amp.autocast('cuda'):
                    m_pd, bag_pd, o_loss, c_pds, mal_pd = model(pb, pc, ubs, uv, bm)
                    
                    l_seg = dice_loss(m_pd, m_gt) + F.binary_cross_entropy_with_logits(m_pd, m_gt)
                    l_mal = criterion_mal(mal_pd.view(-1), ml.view(-1))
                    l_bag = dice_loss(bag_pd.view(-1, 1, 256, 256), ubs_m.view(-1, 1, 256, 256)) if uv.sum() > 0 else 0.0
                    l_c = sum([criterion_c(p, cl[:, i]) for i, p in enumerate(c_pds)]) / 7
                    
                    loss = 1.0 * l_seg + 0.5 * l_bag + 2.0 * l_mal + 1.0 * l_c + 0.05 * o_loss
                
                if torch.isnan(loss): optimizer.zero_grad(); continue

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer); scaler.update(); t_loss += loss.item()

            scheduler.step()
            
            model.eval()
            val_records = []
            with torch.no_grad():
                for batch in val_loader:
                    pb, pc, m_gt = batch["pb"].to(CONFIG["device"]), batch["pc"].to(CONFIG["device"]), batch["mask_main"].to(CONFIG["device"])
                    ubs, uv, bm, ml = batch["ubs"].to(CONFIG["device"]), batch["uv"].to(CONFIG["device"]), batch["bm"].to(CONFIG["device"]), batch["mal"].to(CONFIG["device"])
                    
                    m_pd, _, _, _, mal_pd = model(pb, pc, ubs, uv, bm)
                    
                    p_np = torch.sigmoid(m_pd[0,0]).cpu().numpy()
                    g_np = m_gt[0,0].cpu().numpy()
                    seg_scores = calculate_segmentation_metrics(p_np, g_np)
                    
                    val_records.append({
                        "Patient": batch["p_name"][0], "Mal_Prob": torch.sigmoid(mal_pd).item(), 
                        "Mal_GT": ml.item(), "DSC": seg_scores["DSC"]
                    })
                    
            df_val = pd.DataFrame(val_records)
            v_agg = df_val.groupby("Patient").agg({"Mal_Prob": "mean", "Mal_GT": "first", "DSC": "mean"}).reset_index()
            
            val_auc = roc_auc_score(v_agg["Mal_GT"], v_agg["Mal_Prob"]) if len(v_agg["Mal_GT"].unique()) > 1 else 0.0
            val_dsc = v_agg["DSC"].mean()
            cur_combined = (val_auc + val_dsc) / 2.0
            
            if cur_combined > best_combined:
                best_combined = cur_combined
                torch.save(model.state_dict(), os.path.join(fold_dir, "best_combined_model.pth"))
                log(f"Fold {fold} Epoch {epoch+1} | AUC: {val_auc:.4f} | DSC: {val_dsc:.4f} --> [Best Model Saved]", fold_log)

        log(f"Fold {fold} Training Finished. Testing on Independent Test Set...", overall_log)
        
        model.load_state_dict(torch.load(os.path.join(fold_dir, "best_combined_model.pth")))
        model.eval()
        
        test_records = []
        with torch.no_grad():
            for batch in tqdm(test_loader, desc=f"Fold {fold} Testing", leave=False):
                pb, pc, m_gt = batch["pb"].to(CONFIG["device"]), batch["pc"].to(CONFIG["device"]), batch["mask_main"].to(CONFIG["device"])
                ubs, uv, bm, ml = batch["ubs"].to(CONFIG["device"]), batch["uv"].to(CONFIG["device"]), batch["bm"].to(CONFIG["device"]), batch["mal"].to(CONFIG["device"])
                
                m_pd, _, _, _, mal_pd = model(pb, pc, ubs, uv, bm)
                
                p_np = torch.sigmoid(m_pd[0,0]).cpu().numpy()
                g_np = m_gt[0,0].cpu().numpy()
                seg_scores = calculate_segmentation_metrics(p_np, g_np)
                
                rec = {
                    "Patient": batch["p_name"][0], 
                    "Mal_Prob": torch.sigmoid(mal_pd).item(), "Mal_GT": ml.item()
                }
                rec.update(seg_scores)
                test_records.append(rec)
                
        df_test_res = pd.DataFrame(test_records)
        t_agg = df_test_res.groupby("Patient").agg({
            "Mal_Prob": "mean", "Mal_GT": "first", 
            "DSC": "mean", "IoU": "mean", "HD": "mean", "PA": "mean"
        }).reset_index()
        
        y_true = t_agg["Mal_GT"].values
        y_prob = t_agg["Mal_Prob"].values
        y_pred = (y_prob > 0.5).astype(int)
        
        fold_metrics = {
            "Fold": fold,
            "AUC": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0,
            "Accuracy": accuracy_score(y_true, y_pred),
            "F1-Score": f1_score(y_true, y_pred, zero_division=0),
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "Recall": recall_score(y_true, y_pred, zero_division=0),
            "DSC": t_agg["DSC"].mean(),
            "IoU": t_agg["IoU"].mean(),
            "HD": t_agg["HD"].mean(),
            "PA": t_agg["PA"].mean()
        }
        
        log(f"--- Fold {fold} Test Result ---", overall_log)
        log(f"AUC: {fold_metrics['AUC']:.4f} | Acc: {fold_metrics['Accuracy']:.4f} | DSC: {fold_metrics['DSC']:.4f}", overall_log)
        all_fold_metrics.append(fold_metrics)
        
        t_agg.to_csv(os.path.join(fold_dir, "test_predictions.csv"), index=False)

    log(f"\n{'='*20} 5-Fold Cross Validation Complete {'='*20}", overall_log)
    df_all_metrics = pd.DataFrame(all_fold_metrics)
    
    summary = {"Fold": "Mean ± STD"}
    for col in df_all_metrics.columns:
        if col != "Fold":
            mean_val = df_all_metrics[col].mean()
            std_val = df_all_metrics[col].std()
            summary[col] = f"{mean_val:.4f} ± {std_val:.4f}"
            
    df_all_metrics = df_all_metrics._append(summary, ignore_index=True)
    
    final_csv_path = os.path.join(CONFIG["output_root"], "kfold_metrics_summary.csv")
    df_all_metrics.to_csv(final_csv_path, index=False)
    
    log(f"Final Summary saved to: {final_csv_path}", overall_log)
    print(df_all_metrics.to_string(index=False))

if __name__ == "__main__":
    run_kfold()