
import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[0]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT

import os
import cv2
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
from tqdm import tqdm

from advanced_models import Advanced_CMGC_Net

CONFIG = {
    "test_dir": str(DATA_ROOT / 'PreprocessedTestData'),
    "test_csv": str(DATA_ROOT / 'advanced_test_clinical_data.csv'),
    "train_csv": str(DATA_ROOT / 'advanced_clinical_data.csv'),
    "checkpoint_path": str(CODE_ROOT / 'checkpoints_advanced' / 'best_combined_model.pth'), 
    "output_dir": str(CODE_ROOT / 'interpretability_vis' / 'All_Patients_CAM'),
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}

class GradCamDataset(Dataset):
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
            
            bm = (p_row.iloc[0][['age', 'menopausal', 'max_diam', 'HE4', 'AFP', 'CEA', 'CA125', 'CA153', 'CA199', 'CA724']].values.astype(np.float32)-self.bm_means)/self.bm_stds
            p_orig = os.path.join(p_dir, "Original")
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
                samples.append({
                    "p_orig": p_orig, "pc_f": target_f, "pb_f": pb_f, 
                    "bag_fs": bag_fs, "bm": bm, "patient": p_name
                })
        return samples

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        
        def r_img(f):
            if not f: return np.zeros((3, *self.target_size), dtype=np.float32)
            img = cv2.imread(os.path.join(s["p_orig"], f))
            return np.transpose(cv2.resize(img, self.target_size).astype(np.float32)/255.0, (2,0,1))
            
        pc_tensor, pb_tensor = r_img(s["pc_f"]), r_img(s["pb_f"])
        b_imgs, b_v, padded_bag_fs = [], [], []

        for i in range(self.max_bag):
            if i < len(s["bag_fs"]):
                b_imgs.append(r_img(s["bag_fs"][i]))
                b_v.append(1.0)
                padded_bag_fs.append(s["bag_fs"][i])
            else:
                b_imgs.append(np.zeros((3, *self.target_size), dtype=np.float32))
                b_v.append(0.0)
                padded_bag_fs.append("")

        return {
            "pb": torch.from_numpy(pb_tensor).float(), 
            "pc": torch.from_numpy(pc_tensor).float(),
            "ubs": torch.from_numpy(np.stack(b_imgs)).float(), 
            "uv": torch.from_numpy(np.array(b_v)).float(),
            "bm": torch.from_numpy(s["bm"]).float(),
            "pc_f": s["pc_f"] if s["pc_f"] else "",
            "pb_f": s["pb_f"] if s["pb_f"] else "",
            "bag_fs": padded_bag_fs,
            "p_name": s["patient"],
            "p_orig": s["p_orig"]
        }

class MultiBranch_GradCAM:
    def __init__(self, model):
        self.model = model
        self.model.eval()
        self.act_c, self.grad_c = None, None
        self.act_b, self.grad_b = [], []
        
        model.enc_c[-1].register_forward_hook(self.fw_hook_c)
        model.enc_c[-1].register_full_backward_hook(self.bw_hook_c)
        
        model.enc_b[-1].register_forward_hook(self.fw_hook_b)
        model.enc_b[-1].register_full_backward_hook(self.bw_hook_b)

    def fw_hook_c(self, m, i, o): self.act_c = o.detach()
    def bw_hook_c(self, m, gi, go): self.grad_c = go[0].detach()

    def fw_hook_b(self, m, i, o): self.act_b.append(o.detach())
    def bw_hook_b(self, m, gi, go): self.grad_b.append(go[0].detach())

    def generate(self, pb, pc, ubs, uv, bm):
        self.act_b.clear()
        self.grad_b.clear()
        self.model.zero_grad()
        
        pb.requires_grad_(True); pc.requires_grad_(True); ubs.requires_grad_(True)
        _, _, _, _, mal_pred = self.model(pb, pc, ubs, uv, bm)
        
        score = mal_pred[0, 0]
        score.backward()
        
        cams = {}
        if self.grad_c is not None and self.act_c is not None:
            w_c = torch.mean(self.grad_c, dim=[2, 3], keepdim=True)
            cam_c = F.relu(torch.sum(w_c * self.act_c, dim=1)).squeeze(0).cpu().numpy()
            cams['pc'] = self.normalize(cam_c)
            
        if len(self.act_b) == 2 and len(self.grad_b) == 2:
            w_pb = torch.mean(self.grad_b[1], dim=[2, 3], keepdim=True)
            cam_pb = F.relu(torch.sum(w_pb * self.act_b[0], dim=1)).squeeze(0).cpu().numpy()
            cams['pb'] = self.normalize(cam_pb)
            
            w_ubs = torch.mean(self.grad_b[0], dim=[2, 3], keepdim=True)
            cam_ubs = F.relu(torch.sum(w_ubs * self.act_b[1], dim=1)).cpu().numpy() # Shape: (B*N, 8, 8)
            cams['ubs'] = [self.normalize(c) for c in cam_ubs]
            
        return cams

    def normalize(self, cam):
        cam = cam - cam.min()
        max_val = cam.max()
        return cam / max_val if max_val > 0 else cam

def overlay_and_save(img_path, cam, save_path):
    if not os.path.exists(img_path) or cam is None: return
    img = cv2.resize(cv2.imread(img_path), (256, 256))
    img_float = np.float32(img) / 255.0
    
    heatmap = cv2.applyColorMap(np.uint8(255 * cv2.resize(cam, (256, 256))), cv2.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255.0
    
    cam_result = np.uint8(255 * (heatmap * 0.5 + img_float * 0.5))
    cv2.imwrite(save_path, cam_result)

def run_gradcam_all():
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    
    model = Advanced_CMGC_Net(num_classes_list=[4, 2, 2, 2, 2, 2, 2], bm_dim=10).to(CONFIG["device"])
    model.load_state_dict(torch.load(CONFIG["checkpoint_path"], map_location=CONFIG["device"]))
    
    grad_cam = MultiBranch_GradCAM(model)
    ds = GradCamDataset(CONFIG["test_dir"], CONFIG["test_csv"], CONFIG["train_csv"])
    loader = DataLoader(ds, batch_size=1, shuffle=False)
    
    print("Generating Grad-CAM Heatmaps for ALL images...")
    for batch in tqdm(loader):
        pb, pc, ubs = batch["pb"].to(CONFIG["device"]), batch["pc"].to(CONFIG["device"]), batch["ubs"].to(CONFIG["device"])
        uv, bm = batch["uv"].to(CONFIG["device"]), batch["bm"].to(CONFIG["device"])
        p_name, p_orig = batch["p_name"][0], batch["p_orig"][0]
        
        patient_save_dir = os.path.join(CONFIG["output_dir"], p_name)
        os.makedirs(patient_save_dir, exist_ok=True)
        
        cams = grad_cam.generate(pb, pc, ubs, uv, bm)
        
        pc_f = batch["pc_f"][0]
        if pc_f and 'pc' in cams:
            overlay_and_save(os.path.join(p_orig, pc_f), cams['pc'], os.path.join(patient_save_dir, pc_f))
            
        pb_f = batch["pb_f"][0]
        if pb_f and 'pb' in cams:
            overlay_and_save(os.path.join(p_orig, pb_f), cams['pb'], os.path.join(patient_save_dir, pb_f))
            
        bag_fs = [fs[0] for fs in batch["bag_fs"]]
        if 'ubs' in cams:
            for idx, u_f in enumerate(bag_fs):
                if u_f and batch["uv"][0, idx].item() == 1.0:
                    overlay_and_save(os.path.join(p_orig, u_f), cams['ubs'][idx], os.path.join(patient_save_dir, u_f))

    print(f"\nAll heatmaps have been organized into patient folders at:\n{CONFIG['output_dir']}")

if __name__ == "__main__":
    run_gradcam_all()