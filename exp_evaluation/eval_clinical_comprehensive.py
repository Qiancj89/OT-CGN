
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
from torch.utils.data import DataLoader, Dataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_curve, auc, accuracy_score, precision_score, recall_score, f1_score, cohen_kappa_score, hamming_loss, precision_recall_curve, average_precision_score)
from scipy.spatial.distance import directed_hausdorff
from tqdm import tqdm
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from exp_baseline.baseline_models import (
    Standard_UNet, ResNet50_MultiModal, DenseNet121_MultiModal, 
    UNetPlusPlus, MTL_ConvNeXt_Vanilla, FusionTransformer, 
    nnUNet_2D_Core, TransUNet_Lite, SwinUNet_Core
)
from advanced_models import Advanced_CMGC_Net

from exp_baseline.unified_baseline_models import (
    SingleModal_Baseline, ABMIL_Baseline, TransMIL_Baseline,
    Fusion_GCN_Baseline, MTANet_Baseline, ACSNet_Baseline,
    NMTNet_Baseline, RMTLNet_Baseline, SAM_MTL_Baseline
)

torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

CONFIG = {
    "test_dir": str(DATA_ROOT / 'PreprocessedTestData'),
    "test_csv": str(DATA_ROOT / 'advanced_test_clinical_data.csv'),
    "train_csv": str(DATA_ROOT / 'advanced_clinical_data.csv'),
    "checkpoint_root": str(CODE_ROOT / 'exp_baseline'),
    "advanced_checkpoint": str(CODE_ROOT / 'checkpoints_advanced'),
    "save_dir": str(CODE_ROOT / 'exp_evaluation'),
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}

class DescriptorSumPredictor(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, clin):
        risk_score = clin.float().sum(dim=1)
        prob = (risk_score / 16.0).clamp(1e-4, 1 - 1e-4)
        logit = torch.log(prob / (1.0 - prob))
        return logit

class TruePatientLevelDataset(Dataset):
    def __init__(self, data_dir, csv_path, train_csv_path, target_size=(256, 256), max_bag_size=10):
        self.data_dir, self.df = data_dir, pd.read_csv(csv_path); self.target_size, self.max_bag = target_size, max_bag_size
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
            clin = p_row.iloc[0][['Internal_Echo', 'Morphology', 'Boundary', 'Solid', 'Separation', 'Nipple', 'Blood_Flow']].values.astype(np.int64)
            bm = (p_row.iloc[0][['age', 'menopausal', 'max_diam', 'HE4', 'AFP', 'CEA', 'CA125', 'CA153', 'CA199', 'CA724']].values.astype(np.float32)-self.bm_means)/self.bm_stds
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
                mask_source_f = target_f
                if "zy_right" in target_f.lower() and pb_f: mask_source_f = pb_f
                samples.append({"p_orig": p_orig, "p_mask": p_mask, "pc_f": target_f, "pb_f": pb_f, "mask_f": mask_source_f, "bag_fs": bag_fs, "clin": clin, "bm": bm, "mal": mal, "patient": p_name})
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
            if not os.path.exists(p): return np.zeros((1, *self.target_size), dtype=np.float32)
            mask = cv2.imread(p, 0); return (cv2.resize(mask, self.target_size, interpolation=cv2.INTER_NEAREST).reshape(1, *self.target_size) > 127).astype(np.float32)
        pc, pb = r_img(s["pc_f"]), r_img(s["pb_f"])
        if pc is None: pc = np.zeros((3, *self.target_size), dtype=np.float32)
        if pb is None: pb = np.zeros_like(pc)
        m_gt = r_mask(s["mask_f"])
        b_imgs, b_v = [], []
        for i in range(self.max_bag):
            if i < len(s["bag_fs"]): b_imgs.append(r_img(s["bag_fs"][i])); b_v.append(1.0)
            else: b_imgs.append(np.zeros((3, *self.target_size), dtype=np.float32)); b_v.append(0.0)
        return {"pb": torch.from_numpy(pb).float(), "pc": torch.from_numpy(pc).float(), "mask_gt": torch.from_numpy(m_gt).float(), "ubs": torch.from_numpy(np.stack(b_imgs)).float(), "uv": torch.from_numpy(np.array(b_v)).float(), "clin": torch.from_numpy(s["clin"]).float(), "bm": torch.from_numpy(s["bm"]).float(), "mal": torch.from_numpy(s["mal"]).float(), "patient": s["patient"], "pc_f": s["pc_f"]}

def calculate_segmentation_metrics(pred, gt):
    pred, gt = (pred > 0.5).astype(np.uint8), (gt > 0.5).astype(np.uint8)
    inter, union, p_sum, g_sum = np.logical_and(pred, gt).sum(), np.logical_or(pred, gt).sum(), float(pred.sum()), float(gt.sum())
    dsc = (2 * inter) / (p_sum + g_sum) if (p_sum + g_sum) > 0 else 1.0
    iou = inter / union if union > 0 else 1.0
    p_c, g_c = np.argwhere(pred), np.argwhere(gt)
    hd = max(directed_hausdorff(p_c, g_c)[0], directed_hausdorff(g_c, p_c)[0]) if len(p_c)>0 and len(g_c)>0 else 362.0
    return {"DSC": dsc, "IoU": iou, "HD": hd, "VOE": 100*(1-iou), "RVD": 100*(p_sum-g_sum)/g_sum if g_sum>0 else 0, "PA": (pred==gt).mean()}

def calculate_classification_metrics(y_true, y_scores):
    y_true, y_scores = np.array(y_true), np.array(y_scores)
    y_pred = (y_scores > 0.5).astype(int)
    m = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, zero_division=0),
        "Macro-F1": f1_score(y_true, y_pred, average='macro', zero_division=0),
        "Weighted-F1": f1_score(y_true, y_pred, average='weighted', zero_division=0),
        "Cohen_Kappa": cohen_kappa_score(y_true, y_pred),
        "Hamming_Loss": hamming_loss(y_true, y_pred)
    }
    if len(np.unique(y_true)) > 1: m["AUC"] = auc(*roc_curve(y_true, y_scores)[:2])
    else: m["AUC"] = 0.0
    return m

def evaluate_all():
    os.makedirs(CONFIG["save_dir"], exist_ok=True); device = CONFIG["device"]
    plt.rcParams["font.family"] = "serif"; plt.rcParams["font.serif"] = ["Times New Roman"]; plt.rcParams["font.weight"] = "bold"
    
    test_ds = TruePatientLevelDataset(CONFIG["test_dir"], CONFIG["test_csv"], CONFIG["train_csv"])
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)
    
    num_classes_list = [4, 2, 2, 2, 2, 2, 2]
    concept_names = ['Internal_Echo', 'Morphology', 'Boundary', 'Solid', 'Separation', 'Nipple', 'Blood_Flow']
    
    all_models = {
        "Descriptor_Sum": (DescriptorSumPredictor, "cls"),
        "ResNet50": (ResNet50_MultiModal, "cls"), 
        "DenseNet121": (DenseNet121_MultiModal, "cls"), 
        "FusionTransformer": (FusionTransformer, "cls"),
        "MTL_Vanilla": (MTL_ConvNeXt_Vanilla, "mtl"),
        "UNet": (Standard_UNet, "seg"), 
        "UNetPlusPlus": (UNetPlusPlus, "seg"),
        "nnUNet": (nnUNet_2D_Core, "seg"), 
        "TransUNet": (TransUNet_Lite, "seg"), 
        "SwinUNet": (SwinUNet_Core, "seg"),
        "B_Baseline": (lambda: SingleModal_Baseline(num_classes_list=num_classes_list, modality='B'), "cls_only"),
        "CEUS_Baseline": (lambda: SingleModal_Baseline(num_classes_list=num_classes_list, modality='CEUS'), "cls_only"),
        "ABMIL": (lambda: ABMIL_Baseline(num_classes_list=num_classes_list), "cls_only"),
        "TransMIL": (lambda: TransMIL_Baseline(num_classes_list=num_classes_list), "cls_only"),
        "EarlyFusion": (lambda: Fusion_GCN_Baseline(num_classes_list=num_classes_list, fusion_type='early'), "fusion"),
        "LateFusion": (lambda: Fusion_GCN_Baseline(num_classes_list=num_classes_list, fusion_type='late'), "fusion"),
        "MTANet": (MTANet_Baseline, "mtl_new"),
        "ACSNet": (ACSNet_Baseline, "mtl_new"),
        "NMTNet": (NMTNet_Baseline, "mtl_new"),
        "RMTLNet": (RMTLNet_Baseline, "mtl_new"),
        "SAM_MTL": (SAM_MTL_Baseline, "mtl_new"),
        "Advanced_CMGC_Net": (lambda: Advanced_CMGC_Net(num_classes_list=num_classes_list, bm_dim=10), "mtl_ours")
    }
    
    all_roc_data = []
    new_baselines = ['B_Baseline', 'CEUS_Baseline', 'ABMIL', 'TransMIL', 'EarlyFusion', 'LateFusion', 'MTANet', 'ACSNet', 'NMTNet', 'RMTLNet', 'SAM_MTL']
    
    for name, (model_class, task) in all_models.items():
        print(f"\nComprehensive Evaluation: {name}...")
        model = model_class().to(device)
        
        if name != "Descriptor_Sum":
            if name == "Advanced_CMGC_Net":
                ckpt_path = os.path.join(CONFIG["advanced_checkpoint"], "best_combined_model.pth")
            elif name in new_baselines:
                ckpt_path = os.path.join(CONFIG["checkpoint_root"], f"checkpoints_{name}", "best_auc_model.pth")
                if not os.path.exists(ckpt_path):
                    ckpt_path = os.path.join(CONFIG["checkpoint_root"], f"checkpoints_{name}", "best_model.pth")
            else:
                ckpt_path = os.path.join(CONFIG["checkpoint_root"], f"checkpoints_{name}", "best_model.pth")
            
            if not os.path.exists(ckpt_path):
                ckpt_path = os.path.join(CONFIG["checkpoint_root"], f"checkpoints_{name}", "best_auc_model.pth")
                if not os.path.exists(ckpt_path):
                    print(f"  -> Skipping {name}: Checkpoint not found at {ckpt_path}")
                    continue
                    
            model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
            
        model.eval()
        m_dir = os.path.join(CONFIG["save_dir"], name); os.makedirs(m_dir, exist_ok=True)
        v_dir = os.path.join(m_dir, "visualizations"); os.makedirs(v_dir, exist_ok=True)
        
        slice_records, seg_metrics, concept_records = [], [], []
        
        with torch.no_grad():
            for i, batch in enumerate(tqdm(test_loader, desc=f"Evaluating {name}")):
                pb, pc, gtm = batch["pb"].to(device), batch["pc"].to(device), batch["mask_gt"].to(device)
                ubs, uv, bm = batch["ubs"].to(device), batch["uv"].to(device), batch["bm"].to(device)
                clin = batch["clin"].to(device)
                
                if name == "Descriptor_Sum":
                    out = model(clin)
                else:
                    out = model(pb, pc, ubs, uv, bm)
                
                if task in ["cls", "mtl", "cls_only", "fusion", "mtl_new", "mtl_ours"]:
                    if task == "mtl_ours": cls_out = out[4]
                    elif name == "Descriptor_Sum": cls_out = out
                    elif task == "cls_only": cls_out = out[1] 
                    elif task == "fusion": cls_out = out[3]   
                    elif task == "mtl_new": cls_out = out[1]  
                    else: cls_out = out[0] if isinstance(out, tuple) else out
                        
                    slice_records.append({"Patient": batch["patient"][0], "Prob": torch.sigmoid(cls_out).item(), "GT": int(batch["mal"].item())})
                
                if task in ["seg", "mtl", "fusion", "mtl_new", "mtl_ours"]:
                    if task == "mtl_ours": seg_out = out[0]
                    elif task == "fusion": seg_out = out[0]
                    elif task == "mtl_new": seg_out = out[0]
                    else: seg_out = out[1] if isinstance(out, tuple) else out
                        
                    pd_m_np = torch.sigmoid(seg_out[0,0]).cpu().numpy(); gt_m_np = gtm[0,0].cpu().numpy()
                    seg_metrics.append(calculate_segmentation_metrics(pd_m_np, gt_m_np))
                    
                    vis = np.ascontiguousarray((pc[0].cpu().numpy().transpose(1, 2, 0)*255).astype(np.uint8))
                    c_gt, _ = cv2.findContours((gt_m_np*255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    c_pd, _ = cv2.findContours(((pd_m_np>0.5)*255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(vis, c_gt, -1, (0,0,255), 2); cv2.drawContours(vis, c_pd, -1, (0,255,0), 2)
                    cv2.imwrite(os.path.join(v_dir, f"{batch['patient'][0]}_{batch['pc_f'][0]}"), vis)

                has_concepts = False
                if task == "mtl_ours":
                    concept_preds = out[3]
                    has_concepts = True
                elif task == "cls_only" and name in new_baselines: 
                    concept_preds = out[0]
                    has_concepts = True
                elif task == "fusion": 
                    concept_preds = out[2]
                    has_concepts = True

                if has_concepts:
                    c_gts = clin.cpu().numpy()[0]
                    record = {"Patient": batch["patient"][0]}
                    for c_idx, c_name in enumerate(concept_names):
                        c_prob = torch.softmax(concept_preds[c_idx], dim=1).cpu().numpy()[0]
                        c_pred = np.argmax(c_prob)
                        record[f"{c_name}_GT"] = int(c_gts[c_idx])
                        record[f"{c_name}_Pred"] = int(c_pred)
                        record[f"{c_name}_Prob_Max"] = float(np.max(c_prob))
                    concept_records.append(record)
        
        if slice_records:
            df_s = pd.DataFrame(slice_records); p_agg = df_s.groupby("Patient").agg({"Prob": "mean", "GT": "first"}).reset_index()
            all_roc_data.append((name, p_agg["GT"], p_agg["Prob"]))
            pd.DataFrame([calculate_classification_metrics(p_agg["GT"], p_agg["Prob"])]).to_csv(os.path.join(m_dir, "classification_metrics.csv"), index=False)
        if seg_metrics:
            df_seg = pd.DataFrame(seg_metrics); df_seg.to_csv(os.path.join(m_dir, "segmentation_metrics_detailed.csv"), index=False)
            df_seg.mean().to_frame().T.to_csv(os.path.join(m_dir, "segmentation_metrics_summary.csv"), index=False)
        
        if concept_records:
            df_concepts = pd.DataFrame(concept_records)
            df_concepts.to_csv(os.path.join(m_dir, "clinical_concepts_patient_predictions.csv"), index=False)

            concept_summary = []
            for c_name in concept_names:
                gt = df_concepts[f"{c_name}_GT"]
                pred = df_concepts[f"{c_name}_Pred"]
                concept_summary.append({
                    "Concept": c_name,
                    "Accuracy": accuracy_score(gt, pred),
                    "Macro_F1": f1_score(gt, pred, average='macro', zero_division=0),
                    "Weighted_F1": f1_score(gt, pred, average='weighted', zero_division=0)
                })
            df_concept_summary = pd.DataFrame(concept_summary)
            
            mean_row = pd.DataFrame(df_concept_summary.mean(numeric_only=True)).T
            mean_row["Concept"] = "Average"
            df_concept_summary = pd.concat([df_concept_summary, mean_row], ignore_index=True)
            df_concept_summary.to_csv(os.path.join(m_dir, "clinical_concepts_summary.csv"), index=False)

        del model
        torch.cuda.empty_cache()

    plt.figure(figsize=(12, 10))
    for name, yt, ys in all_roc_data:
        fpr, tpr, _ = roc_curve(yt, ys)
        
        if name == "Advanced_CMGC_Net":
            plt.plot(fpr, tpr, label=f"Ours (AUC={auc(fpr, tpr):.4f})", color='red', linewidth=3.5, zorder=100)
        elif name == "Descriptor_Sum":
            plt.plot(fpr, tpr, label=f"Feature Sum (AUC={auc(fpr, tpr):.4f})", linestyle='-.', color='black', linewidth=2.0)
        elif name in new_baselines:
            plt.plot(fpr, tpr, label=f"{name}+BM (AUC={auc(fpr, tpr):.4f})", linewidth=1.5, alpha=0.85)
        else:
            plt.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.4f})", linewidth=1.2, alpha=0.6)
            
    plt.plot([0,1],[0,1], 'k--', alpha=0.5)
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Comparison of Patient-Level ROC Curves', fontsize=14)
    plt.legend(loc="lower right", fontsize=9)
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(CONFIG["save_dir"], "overall_comparison_roc.pdf"), format='pdf', bbox_inches='tight')
    plt.savefig(os.path.join(CONFIG["save_dir"], "overall_comparison_roc.png"), format='png', dpi=300, bbox_inches='tight')
    
    plt.figure(figsize=(12, 10))
    for name, yt, ys in all_roc_data:
        precision, recall, _ = precision_recall_curve(yt, ys)
        ap = average_precision_score(yt, ys)
        
        if name == "Advanced_CMGC_Net":
            plt.plot(recall, precision, label=f"Ours (AP={ap:.4f})", color='red', linewidth=3.5, zorder=100)
        elif name == "Descriptor_Sum":
            plt.plot(recall, precision, label=f"Feature Sum (AP={ap:.4f})", linestyle='-.', color='black', linewidth=2.0)
        elif name in new_baselines:
            plt.plot(recall, precision, label=f"{name}+BM (AP={ap:.4f})", linewidth=1.5, alpha=0.85)
        else:
            plt.plot(recall, precision, label=f"{name} (AP={ap:.4f})", linewidth=1.2, alpha=0.6)
            
    plt.xlabel('Recall (Sensitivity)', fontsize=12)
    plt.ylabel('Precision (Positive Predictive Value)', fontsize=12)
    plt.title('Comparison of Patient-Level Precision-Recall Curves', fontsize=14)
    plt.legend(loc="lower left", fontsize=9)
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(CONFIG["save_dir"], "overall_comparison_pr.pdf"), format='pdf', bbox_inches='tight')
    plt.savefig(os.path.join(CONFIG["save_dir"], "overall_comparison_pr.png"), format='png', dpi=300, bbox_inches='tight')

    print(f"\nEvaluation complete. Results, ROC curve, and P-R curve charts are successfully saved in {CONFIG['save_dir']}")

if __name__ == "__main__": 
    evaluate_all()
