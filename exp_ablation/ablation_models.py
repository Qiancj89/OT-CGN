
import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[1]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights

class SpatialAlignedOT(nn.Module):
    def __init__(self, dim, epsilon=0.1, iters=5):
        super().__init__()
        self.epsilon = epsilon
        self.iters = iters
        self.use_transport = True
        self.proj_q = nn.Conv2d(dim, dim // 4, 1)
        self.proj_k = nn.Conv2d(dim, dim // 4, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
    def forward(self, feat_b, feat_c):
        with torch.amp.autocast('cuda', enabled=False):
            fb32, fc32 = feat_b.float(), feat_c.float()
            if not self.use_transport:
                return (fc32 + self.gamma * fb32).type_as(feat_c)
            B, C, H, W = fc32.shape
            M = H * W
            q = self.proj_q(fc32).view(B, -1, M).permute(0, 2, 1) 
            k = self.proj_k(fb32).view(B, -1, M) 
            dist = 1.0 - torch.bmm(F.normalize(q, dim=-1), F.normalize(k, dim=1))
            K = torch.exp(-dist / self.epsilon)
            u = torch.ones(B, M, device=fc32.device) / M
            v = torch.ones(B, M, device=fc32.device) / M
            for _ in range(self.iters):
                u = 1.0 / (torch.bmm(K, v.unsqueeze(-1)).squeeze(-1) + 1e-7)
                v = 1.0 / (torch.bmm(K.transpose(1, 2), u.unsqueeze(-1)).squeeze(-1) + 1e-7)
            P = u.unsqueeze(-1) * K * v.unsqueeze(1) 
            feat_b_flat = fb32.view(B, C, M)
            feat_b_aligned = torch.bmm(feat_b_flat, P.transpose(1, 2) * M).view(B, C, H, W)
            out = fc32 + self.gamma * feat_b_aligned
        return out.type_as(feat_c)

class OrthogonalConceptGenerator(nn.Module):
    def __init__(self, in_dim, concept_dim, num_concepts):
        super().__init__()
        self.generators = nn.ModuleList([
            nn.Sequential(nn.Linear(in_dim, concept_dim), nn.ReLU(), nn.Linear(concept_dim, concept_dim))
            for _ in range(num_concepts)
        ])
    def forward(self, x): return [gen(x) for gen in self.generators]

class GCNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.projection = nn.Linear(in_features, out_features)
    def forward(self, x, adj): return F.relu(torch.bmm(adj, self.projection(x)))

class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        scale = torch.cat([avg_out, max_out], dim=1)
        return x * self.sigmoid(self.conv(scale))

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv1 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.InstanceNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.InstanceNorm2d(out_channels)
        self.act = nn.GELU()
        self.sa = SpatialAttention()
    def forward(self, x):
        x = self.up(x)
        res = x
        feat = self.act(self.norm1(self.conv1(x)))
        feat = self.norm2(self.conv2(feat))
        return self.act(self.sa(feat) + res)

class EnhancedOTDecoder(nn.Module):
    def __init__(self, dim=768):
        super().__init__()
        self.up_conv1 = DecoderBlock(dim, dim//2)
        self.up_conv2 = DecoderBlock(dim//2, dim//4)
        self.up_conv3 = DecoderBlock(dim//4, dim//8)
        self.up_conv4 = DecoderBlock(dim//8, 64)
        self.up_conv5 = DecoderBlock(64, 32)
        self.seg_head = nn.Conv2d(32, 1, 1)
    def forward(self, x):
        return self.seg_head(self.up_conv5(self.up_conv4(self.up_conv3(self.up_conv2(self.up_conv1(x))))))

class Model_Full(nn.Module):
    def __init__(self, num_classes_list=[4, 2, 2, 2, 2, 2, 2], concept_dim=128, bm_dim=10):
        super().__init__()
        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        self.enc_b = convnext_tiny(weights=weights).features
        self.enc_c = convnext_tiny(weights=weights).features
        self.sa_ot = SpatialAlignedOT(dim=768)
        self.use_biomarker_input = True
        self.num_concepts = len(num_classes_list)
        self.concept_gen = OrthogonalConceptGenerator(768*2, concept_dim, self.num_concepts)
        self.global_gen = nn.Linear(768*2, concept_dim) 
        self.bm_gen = nn.Sequential(nn.Linear(bm_dim, 64), nn.LayerNorm(64), nn.Dropout(p=0.4), nn.GELU(), nn.Linear(64, concept_dim))
        self.num_nodes = self.num_concepts + 2 
        self.adj_matrix = nn.Parameter(torch.rand(1, self.num_nodes, self.num_nodes))
        self.gcn1, self.gcn2 = GCNLayer(concept_dim, 64), GCNLayer(64, 32)
        self.mal_head = nn.Sequential(nn.Linear(32 * self.num_nodes, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, 1))
        self.concept_classifiers = nn.ModuleList([nn.Linear(concept_dim, nc) for nc in num_classes_list])
        self.decoder_main = EnhancedOTDecoder(dim=768)
        self.decoder_aux = EnhancedOTDecoder(dim=768)
        self.mil_attn = nn.Sequential(nn.Linear(768, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward(self, pb, pc, ubs, uv, bm):
        B, N = pc.shape[0], ubs.shape[1]
        f_b, f_c = self.enc_b(pb), self.enc_c(pc)
        f_c_aligned = self.sa_ot(f_b, f_c)
        f_ubs_flat = self.enc_b(ubs.view(-1, 3, 256, 256))
        gap_ubs = F.adaptive_avg_pool2d(f_ubs_flat, (1, 1)).view(B, N, 768)
        att = F.softmax(self.mil_attn(gap_ubs).masked_fill(uv.unsqueeze(-1)==0, -100.0), dim=1)
        f_bag = torch.sum(att * gap_ubs, dim=1)
        gap_paired = F.adaptive_avg_pool2d(f_c_aligned, (1,1)).view(B, -1)
        combined_global = torch.cat([gap_paired, f_bag], dim=1)
        concepts = self.concept_gen(combined_global) 
        diag_node = self.global_gen(combined_global).unsqueeze(1)
        if not self.use_biomarker_input: bm = torch.zeros_like(bm)
        if self.training and torch.rand(1).item() < 0.3: bm = torch.zeros_like(bm)
        bm_node = self.bm_gen(bm).unsqueeze(1)
        graph_nodes = torch.cat([torch.stack(concepts, dim=1), diag_node, bm_node], dim=1)
        adj = F.softmax(self.adj_matrix.expand(B, -1, -1), dim=-1)
        gcn_out = self.gcn2(self.gcn1(graph_nodes, adj), adj)
        malignancy_pred = self.mal_head(gcn_out.view(B, -1))
        concept_preds = [self.concept_classifiers[i](concepts[i]) for i in range(self.num_concepts)]
        mask_pd_main = self.decoder_main(f_c_aligned)
        mask_pd_bag = self.decoder_aux(f_ubs_flat).view(B, N, 1, 256, 256)
        
        ortho_loss = 0
        if self.training:
            c_tensor = torch.stack(concepts, dim=1)
            sim = torch.bmm(c_tensor, c_tensor.transpose(1, 2))
            identity = torch.eye(self.num_concepts, device=pc.device).unsqueeze(0)
            ortho_loss = torch.sum((sim - identity) ** 2) / B
            
        return mask_pd_main, mask_pd_bag, ortho_loss, concept_preds, malignancy_pred

class Model_No_BM_Input(Model_Full):
    def __init__(self, num_classes_list=[4, 2, 2, 2, 2, 2, 2], concept_dim=128, bm_dim=10):
        super().__init__(num_classes_list, concept_dim, bm_dim)
        self.use_biomarker_input = False

class Model_No_Transport(Model_Full):
    def __init__(self, num_classes_list=[4, 2, 2, 2, 2, 2, 2], concept_dim=128, bm_dim=10):
        super().__init__(num_classes_list, concept_dim, bm_dim)
        self.sa_ot.use_transport = False

class Model_No_BM(Model_Full):
    def __init__(self, num_classes_list=[4, 2, 2, 2, 2, 2, 2], concept_dim=128):
        super().__init__(num_classes_list, concept_dim, bm_dim=10)
        self.bm_gen = None
        self.num_nodes = self.num_concepts + 1
        self.adj_matrix = nn.Parameter(torch.rand(1, self.num_nodes, self.num_nodes))
        self.mal_head = nn.Sequential(nn.Linear(32 * self.num_nodes, 128), nn.ReLU(), nn.Dropout(0.5), nn.Linear(128, 1))

    def forward(self, pb, pc, ubs, uv, bm):
        B, N = pc.shape[0], ubs.shape[1]
        f_b, f_c = self.enc_b(pb), self.enc_c(pc)
        f_c_aligned = self.sa_ot(f_b, f_c)
        f_ubs_flat = self.enc_b(ubs.view(-1, 3, 256, 256))
        gap_ubs = F.adaptive_avg_pool2d(f_ubs_flat, (1, 1)).view(B, N, 768)
        att = F.softmax(self.mil_attn(gap_ubs).masked_fill(uv.unsqueeze(-1)==0, -100.0), dim=1)
        f_bag = torch.sum(att * gap_ubs, dim=1)
        gap_paired = F.adaptive_avg_pool2d(f_c_aligned, (1,1)).view(B, -1)
        combined_global = torch.cat([gap_paired, f_bag], dim=1)
        
        concepts = self.concept_gen(combined_global) 
        diag_node = self.global_gen(combined_global).unsqueeze(1)
        
        graph_nodes = torch.cat([torch.stack(concepts, dim=1), diag_node], dim=1)
        adj = F.softmax(self.adj_matrix.expand(B, -1, -1), dim=-1)
        gcn_out = self.gcn2(self.gcn1(graph_nodes, adj), adj)
        malignancy_pred = self.mal_head(gcn_out.view(B, -1))
        concept_preds = [self.concept_classifiers[i](concepts[i]) for i in range(self.num_concepts)]
        mask_pd_main = self.decoder_main(f_c_aligned)
        mask_pd_bag = self.decoder_aux(f_ubs_flat).view(B, N, 1, 256, 256)
        
        ortho_loss = 0
        if self.training:
            c_tensor = torch.stack(concepts, dim=1)
            sim = torch.bmm(c_tensor, c_tensor.transpose(1, 2))
            identity = torch.eye(self.num_concepts, device=pc.device).unsqueeze(0)
            ortho_loss = torch.sum((sim - identity) ** 2) / B
        return mask_pd_main, mask_pd_bag, ortho_loss, concept_preds, malignancy_pred

class Model_No_Unpaired(Model_Full):
    def __init__(self, num_classes_list=[4, 2, 2, 2, 2, 2, 2], concept_dim=128, bm_dim=10):
        super().__init__(num_classes_list, concept_dim, bm_dim)
        self.mil_attn = None
        self.decoder_aux = None
        self.concept_gen = OrthogonalConceptGenerator(768, concept_dim, self.num_concepts)
        self.global_gen = nn.Linear(768, concept_dim) 

    def forward(self, pb, pc, ubs, uv, bm):
        B = pc.shape[0]
        f_b, f_c = self.enc_b(pb), self.enc_c(pc)
        f_c_aligned = self.sa_ot(f_b, f_c)
        
        combined_global = F.adaptive_avg_pool2d(f_c_aligned, (1,1)).view(B, -1)
        
        concepts = self.concept_gen(combined_global) 
        diag_node = self.global_gen(combined_global).unsqueeze(1)
        if self.training and torch.rand(1).item() < 0.3: bm = torch.zeros_like(bm)
        bm_node = self.bm_gen(bm).unsqueeze(1)
        
        graph_nodes = torch.cat([torch.stack(concepts, dim=1), diag_node, bm_node], dim=1)
        adj = F.softmax(self.adj_matrix.expand(B, -1, -1), dim=-1)
        gcn_out = self.gcn2(self.gcn1(graph_nodes, adj), adj)
        malignancy_pred = self.mal_head(gcn_out.view(B, -1))
        concept_preds = [self.concept_classifiers[i](concepts[i]) for i in range(self.num_concepts)]
        
        mask_pd_main = self.decoder_main(f_c_aligned)
        
        ortho_loss = 0
        if self.training:
            c_tensor = torch.stack(concepts, dim=1)
            sim = torch.bmm(c_tensor, c_tensor.transpose(1, 2))
            identity = torch.eye(self.num_concepts, device=pc.device).unsqueeze(0)
            ortho_loss = torch.sum((sim - identity) ** 2) / B
        return mask_pd_main, None, ortho_loss, concept_preds, malignancy_pred

class Model_No_OT(Model_Full):
    def __init__(self, num_classes_list=[4, 2, 2, 2, 2, 2, 2], concept_dim=128, bm_dim=10):
        super().__init__(num_classes_list, concept_dim, bm_dim)
        self.sa_ot = None
        
    def forward(self, pb, pc, ubs, uv, bm):
        B, N = pc.shape[0], ubs.shape[1]
        f_b, f_c = self.enc_b(pb), self.enc_c(pc)
        f_c_aligned = f_b + f_c
        
        f_ubs_flat = self.enc_b(ubs.view(-1, 3, 256, 256))
        gap_ubs = F.adaptive_avg_pool2d(f_ubs_flat, (1, 1)).view(B, N, 768)
        att = F.softmax(self.mil_attn(gap_ubs).masked_fill(uv.unsqueeze(-1)==0, -100.0), dim=1)
        f_bag = torch.sum(att * gap_ubs, dim=1)
        gap_paired = F.adaptive_avg_pool2d(f_c_aligned, (1,1)).view(B, -1)
        combined_global = torch.cat([gap_paired, f_bag], dim=1)
        
        concepts = self.concept_gen(combined_global) 
        diag_node = self.global_gen(combined_global).unsqueeze(1)
        if self.training and torch.rand(1).item() < 0.3: bm = torch.zeros_like(bm)
        bm_node = self.bm_gen(bm).unsqueeze(1)
        
        graph_nodes = torch.cat([torch.stack(concepts, dim=1), diag_node, bm_node], dim=1)
        adj = F.softmax(self.adj_matrix.expand(B, -1, -1), dim=-1)
        gcn_out = self.gcn2(self.gcn1(graph_nodes, adj), adj)
        malignancy_pred = self.mal_head(gcn_out.view(B, -1))
        concept_preds = [self.concept_classifiers[i](concepts[i]) for i in range(self.num_concepts)]
        mask_pd_main = self.decoder_main(f_c_aligned)
        mask_pd_bag = self.decoder_aux(f_ubs_flat).view(B, N, 1, 256, 256)
        
        ortho_loss = 0
        if self.training:
            c_tensor = torch.stack(concepts, dim=1)
            sim = torch.bmm(c_tensor, c_tensor.transpose(1, 2))
            identity = torch.eye(self.num_concepts, device=pc.device).unsqueeze(0)
            ortho_loss = torch.sum((sim - identity) ** 2) / B
        return mask_pd_main, mask_pd_bag, ortho_loss, concept_preds, malignancy_pred

class Model_No_GCN(Model_Full):
    def __init__(self, num_classes_list=[4, 2, 2, 2, 2, 2, 2], concept_dim=128, bm_dim=10):
        super().__init__(num_classes_list, concept_dim, bm_dim)
        self.adj_matrix = None
        self.gcn1 = None; self.gcn2 = None
        self.concept_classifiers = None
        self.concept_gen = None; self.global_gen = None
        
        self.mal_head = nn.Sequential(
            nn.Linear(768*2 + concept_dim, 256), 
            nn.ReLU(), nn.Dropout(0.5), 
            nn.Linear(256, 1)
        )

    def forward(self, pb, pc, ubs, uv, bm):
        B, N = pc.shape[0], ubs.shape[1]
        f_b, f_c = self.enc_b(pb), self.enc_c(pc)
        f_c_aligned = self.sa_ot(f_b, f_c)
        
        f_ubs_flat = self.enc_b(ubs.view(-1, 3, 256, 256))
        gap_ubs = F.adaptive_avg_pool2d(f_ubs_flat, (1, 1)).view(B, N, 768)
        att = F.softmax(self.mil_attn(gap_ubs).masked_fill(uv.unsqueeze(-1)==0, -100.0), dim=1)
        f_bag = torch.sum(att * gap_ubs, dim=1)
        
        gap_paired = F.adaptive_avg_pool2d(f_c_aligned, (1,1)).view(B, -1)
        combined_global = torch.cat([gap_paired, f_bag], dim=1)
        
        if self.training and torch.rand(1).item() < 0.3: bm = torch.zeros_like(bm)
        bm_node = self.bm_gen(bm)
        
        flat_feats = torch.cat([combined_global, bm_node], dim=1)
        malignancy_pred = self.mal_head(flat_feats)
        
        mask_pd_main = self.decoder_main(f_c_aligned)
        mask_pd_bag = self.decoder_aux(f_ubs_flat).view(B, N, 1, 256, 256)
        
        return mask_pd_main, mask_pd_bag, 0, None, malignancy_pred


class Model_No_Ortho(Model_Full):
    """Controlled full-model variant with only the orthogonality penalty removed."""

    def forward(self, pb, pc, ubs, uv, bm):
        mask_pd_main, mask_pd_bag, _, concept_preds, malignancy_pred = super().forward(
            pb, pc, ubs, uv, bm
        )
        return mask_pd_main, mask_pd_bag, 0.0, concept_preds, malignancy_pred


class Model_MLP_Control(Model_Full):
    """Keep concept nodes and supervision, replacing graph propagation with an MLP."""

    def __init__(self, num_classes_list=[4, 2, 2, 2, 2, 2, 2], concept_dim=128, bm_dim=10):
        super().__init__(num_classes_list, concept_dim, bm_dim)
        self.adj_matrix = None
        self.gcn1 = None
        self.gcn2 = None
        self.mal_head = nn.Sequential(
            nn.Linear(self.num_nodes * concept_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 1),
        )

    def forward(self, pb, pc, ubs, uv, bm):
        B, N = pc.shape[0], ubs.shape[1]
        f_b, f_c = self.enc_b(pb), self.enc_c(pc)
        f_c_aligned = self.sa_ot(f_b, f_c)
        f_ubs_flat = self.enc_b(ubs.view(-1, 3, 256, 256))
        gap_ubs = F.adaptive_avg_pool2d(f_ubs_flat, (1, 1)).view(B, N, 768)
        att = F.softmax(self.mil_attn(gap_ubs).masked_fill(uv.unsqueeze(-1) == 0, -100.0), dim=1)
        f_bag = torch.sum(att * gap_ubs, dim=1)
        gap_paired = F.adaptive_avg_pool2d(f_c_aligned, (1, 1)).view(B, -1)
        combined_global = torch.cat([gap_paired, f_bag], dim=1)

        concepts = self.concept_gen(combined_global)
        diag_node = self.global_gen(combined_global).unsqueeze(1)
        if self.training and torch.rand(1).item() < 0.3:
            bm = torch.zeros_like(bm)
        bm_node = self.bm_gen(bm).unsqueeze(1)
        nodes = torch.cat([torch.stack(concepts, dim=1), diag_node, bm_node], dim=1)
        malignancy_pred = self.mal_head(nodes.reshape(B, -1))
        concept_preds = [self.concept_classifiers[i](concepts[i]) for i in range(self.num_concepts)]
        mask_pd_main = self.decoder_main(f_c_aligned)
        mask_pd_bag = self.decoder_aux(f_ubs_flat).view(B, N, 1, 256, 256)

        ortho_loss = 0.0
        if self.training:
            c_tensor = torch.stack(concepts, dim=1)
            sim = torch.bmm(c_tensor, c_tensor.transpose(1, 2))
            identity = torch.eye(self.num_concepts, device=pc.device).unsqueeze(0)
            ortho_loss = torch.sum((sim - identity) ** 2) / B
        return mask_pd_main, mask_pd_bag, ortho_loss, concept_preds, malignancy_pred
