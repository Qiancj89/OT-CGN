import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
import cv2
import pandas as pd
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    cohen_kappa_score, hamming_loss, roc_curve, auc
)
from scipy.spatial.distance import directed_hausdorff

from advanced_models import Advanced_CMGC_Net

CONFIG = {
    "test_dir": r"D:\OT3\PreprocessedTestData",
    "test_csv": r"D:\OT3\advanced_model\advanced_test_clinical_data.csv",
    "train_csv": r"D:\OT3\advanced_model\advanced_clinical_data.csv",
    "checkpoint_path": r"D:\OT3\advanced_model\checkpoints_advanced\best_combined_model.pth", # 请确保路径正确
    "output_root": r"D:\OT3\advanced_model\inference_results_combined",
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}

NUM_CLASSES_LIST = [4, 2, 2, 2, 2, 2, 2]
CLINICAL_NAMES = ["Internal_Echo", "Morphology", "Boundary", "Solid", "Separation", "Nipple", "Blood_Flow"]

class TruePatientLevelDataset(Dataset):
    def __init__(self, data_dir, csv_path, train_csv_path, target_size=(256, 256), max_bag_size=10):
        self.data_dir, self.df = data_dir, pd.read_csv(csv_path)
        self.target_size, self.max_bag = target_size, max_bag_size
        df_train = pd.read_csv(train_csv_path)
        self.bm_means = df_train[['age', 'menopausal', 'max_diam', 'HE4', 'AFP', 'CEA', 'CA125', 'CA153', 'CA199', 'CA724']].mean().values
        self.bm_stds = df_train[['age', 'menopausal', 'max_diam', 'HE4', 'AFP', 'CEA', 'CA125', 'CA153', 'CA199', 'CA724']].std().values + 1e-8
        self.samples = self._parse_dataset()

    def _parse_dataset(self):
        samples = []
        valid_exts = ('.bmp', '.png', '.jpg', '.jpeg', '.BMP', '.PNG', '.JPG', '.JPEG')
        for p_name in os.listdir(self.data_dir):
            p_dir = os.path.join(self.data_dir, p_name); p_row = self.df[self.df['English_Name'] == p_name]
            if not os.path.isdir(p_dir) or len(p_row) == 0: continue
            
            clin = p_row.iloc[0][CLINICAL_NAMES].values.astype(np.int64)
            bm = (p_row.iloc[0][['age', 'menopausal', 'max_diam', 'HE4', 'AFP', 'CEA', 'CA125', 'CA153', 'CA199', 'CA724']].values.astype(np.float32)-self.bm_means)/self.bm_stds
            mal = np.array([p_row.iloc[0]['Malignant']], dtype=np.float32)
            
            p_orig, p_mask = os.path.join(p_dir, "Original"), os.path.join(p_dir, "Mask")
            if not os.path.exists(p_orig): continue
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
                mask_source_f = target_f
                if "zy_right" in target_f.lower() and pb_f: mask_source_f = pb_f
                
                samples.append({
                    "p_orig": p_orig, "p_mask": p_mask,
                    "pc_f": target_f, "pb_f": pb_f, "mask_f": mask_source_f,
                    "bag_fs": bag_fs, "clin": clin, "bm": bm, "mal": mal, "patient": p_name
                })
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
            "pb": torch.from_numpy(pb_tensor).float(), "pc": torch.from_numpy(pc_tensor).float(),
            "mask_gt": torch.from_numpy(m_main).float(),
            "ubs": torch.from_numpy(np.stack(b_imgs)).float(), "uv": torch.from_numpy(np.array(b_v)).float(),
            "clin": torch.from_numpy(s["clin"]).long(), "bm": torch.from_numpy(s["bm"]).float(),
            "mal": torch.from_numpy(s["mal"]).float(), "p_name": s["patient"], 
            "f_name": s["pc_f"] if s["pc_f"] else (s["pb_f"] if s["pb_f"] else "unknown")
        }

def calculate_segmentation_metrics(pred, gt):
    pred, gt = (pred > 0.5).astype(np.uint8), (gt > 0.5).astype(np.uint8)
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    p_sum, g_sum = float(pred.sum()), float(gt.sum())
    dsc = (2 * inter) / (p_sum + g_sum) if (p_sum + g_sum) > 0 else 1.0
    iou = inter / union if union > 0 else 1.0
    p_c, g_c = np.argwhere(pred), np.argwhere(gt)
    if len(p_c) > 0 and len(g_c) > 0:
        hd = max(directed_hausdorff(p_c, g_c)[0], directed_hausdorff(g_c, p_c)[0])
    else: hd = 0.0 if len(p_c) == 0 and len(g_c) == 0 else 362.0
    return {"DSC": dsc, "IoU": iou, "HD": hd, "VOE": 100*(1-iou), "RVD": 100*(p_sum-g_sum)/g_sum if g_sum>0 else 0, "PA": (pred==gt).mean()}

def run_inference():
    os.makedirs(CONFIG["output_root"], exist_ok=True)
    vis_dir = os.path.join(CONFIG["output_root"], "visualizations")
    os.makedirs(vis_dir, exist_ok=True)
    
    model = Advanced_CMGC_Net()
    model.load_state_dict(torch.load(CONFIG["checkpoint_path"], map_location=CONFIG["device"]))
    model.to(CONFIG["device"]).eval()

    ds = TruePatientLevelDataset(CONFIG["test_dir"], CONFIG["test_csv"], CONFIG["train_csv"])
    loader = DataLoader(ds, batch_size=1, shuffle=False)
    
    records = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Inference Progress"):
            pb, pc, gtm = batch["pb"].to(CONFIG["device"]), batch["pc"].to(CONFIG["device"]), batch["mask_gt"].to(CONFIG["device"])
            ubs, uv, bm = batch["ubs"].to(CONFIG["device"]), batch["uv"].to(CONFIG["device"]), batch["bm"].to(CONFIG["device"])
            
            m_pd, _, _, c_pds, mal_pd = model(pb, pc, ubs, uv, bm)
            
            p_name = batch["p_name"][0]
            f_name_main = batch["f_name"][0]
            p_v_dir = os.path.join(vis_dir, p_name)
            os.makedirs(p_v_dir, exist_ok=True)

            p_m_np = torch.sigmoid(m_pd[0,0]).cpu().numpy()
            g_m_np = gtm[0,0].cpu().numpy()
            seg_scores = calculate_segmentation_metrics(p_m_np, g_m_np)
            
            vis_pc = np.ascontiguousarray((pc[0].cpu().numpy().transpose(1, 2, 0) * 255).astype(np.uint8))
            
            c_gt, _ = cv2.findContours((g_m_np*255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            c_pd, _ = cv2.findContours(((p_m_np>0.5)*255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            cv2.drawContours(vis_pc, c_gt, -1, (0, 0, 255), 2)
            cv2.drawContours(vis_pc, c_pd, -1, (0, 255, 0), 2)
            
            cv2.imwrite(os.path.join(p_v_dir, f_name_main), vis_pc)

            rec = {
                "Patient": p_name, "File": f_name_main,
                "Mal_Prob": torch.sigmoid(mal_pd).item(), "Mal_GT": batch["mal"].item()
            }
            rec.update(seg_scores)
            
            for c_idx, num_c in enumerate(NUM_CLASSES_LIST):
                prob_c = F.softmax(c_pds[c_idx], dim=1).cpu().numpy()[0]
                for i in range(num_c): rec[f"{CLINICAL_NAMES[c_idx]}_Prob_{i}"] = prob_c[i]
                rec[f"{CLINICAL_NAMES[c_idx]}_GT"] = batch["clin"][0, c_idx].item()
            records.append(rec)

    df_records = pd.DataFrame(records)
    df_records.to_csv(os.path.join(CONFIG["output_root"], "inference_slices_detailed.csv"), index=False)
    
    df_seg_summary = df_records[["DSC", "IoU", "HD", "VOE", "RVD", "PA"]].mean().to_frame().T
    df_seg_summary.to_csv(os.path.join(CONFIG["output_root"], "segmentation_metrics_summary.csv"), index=False)
    
    agg_funcs = {"Mal_Prob": "mean", "Mal_GT": "first"}
    for c_idx, c_name in enumerate(CLINICAL_NAMES):
        agg_funcs[f"{c_name}_GT"] = "first"
        for i in range(NUM_CLASSES_LIST[c_idx]): agg_funcs[f"{c_name}_Prob_{i}"] = "mean"
            
    df_patient = df_records.groupby("Patient").agg(agg_funcs).reset_index()
    
    y_true = df_patient["Mal_GT"].values
    y_prob = df_patient["Mal_Prob"].values
    df_patient["Mal_Pred"] = (y_prob > 0.5).astype(int)
    y_pred = df_patient["Mal_Pred"].values
    
    for c_idx, c_name in enumerate(CLINICAL_NAMES):
        prob_cols = [f"{c_name}_Prob_{i}" for i in range(NUM_CLASSES_LIST[c_idx])]
        df_patient[f"{c_name}_Pred"] = df_patient[prob_cols].values.argmax(axis=1)
        
    df_patient.to_csv(os.path.join(CONFIG["output_root"], "inference_patient_predictions.csv"), index=False)
    
    cls_m = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "Macro-F1": f1_score(y_true, y_pred, average='macro', zero_division=0),
        "Weighted-F1": f1_score(y_true, y_pred, average='weighted', zero_division=0),
        "Kappa": cohen_kappa_score(y_true, y_pred),
        "Hamming-Loss": hamming_loss(y_true, y_pred),
        "AUC": auc(*roc_curve(y_true, y_prob)[:2]) if len(np.unique(y_true)) > 1 else 0.0
    }
    pd.DataFrame([cls_m]).to_csv(os.path.join(CONFIG["output_root"], "classification_metrics_summary.csv"), index=False)
    
    print("\nEvaluation Finished")
    print(f"Patient-Level AUC: {cls_m['AUC']:.4f} | Accuracy: {cls_m['Accuracy']:.4f}")
    print(f"Slice-Level Avg DSC: {df_seg_summary['DSC'].iloc[0]:.4f} | HD: {df_seg_summary['HD'].iloc[0]:.4f}")

if __name__ == "__main__": run_inference()