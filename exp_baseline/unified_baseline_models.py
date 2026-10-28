
import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[1]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
import timm

class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(out_ch + skip_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class GCNLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.fc = nn.Linear(in_features, out_features, bias=False)
    def forward(self, x, adj):
        return F.relu(torch.bmm(adj, self.fc(x)))

class GateUnit(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return x * self.gate(x)

class SingleModal_Baseline(nn.Module):
    def __init__(self, num_classes_list, bm_dim=10, modality='B'):
        super().__init__()
        self.modality = modality
        self.encoder = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT).features
        
        self.concept_classifiers = nn.ModuleList([
            nn.Sequential(nn.Dropout(p=0.5), nn.Linear(768, 128), nn.GELU(), nn.Linear(128, num_c)) 
            for num_c in num_classes_list
        ])
        self.final_cls = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(768 + bm_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1)
        )

    def forward(self, pb, pc, ubs, uv, bm):
        x = pb if self.modality == 'B' else pc
        feat = self.encoder(x)
        pooled = F.adaptive_avg_pool2d(feat, (1, 1)).squeeze(-1).squeeze(-1)
        
        concept_preds = [clf(pooled) for clf in self.concept_classifiers]
        mal_pred = self.final_cls(torch.cat([pooled, bm], dim=1))
        return concept_preds, mal_pred


class ABMIL_Baseline(nn.Module):
    def __init__(self, num_classes_list, bm_dim=10):
        super().__init__()
        self.encoder = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT).features
        self.dim = 768
        
        self.attention_V = nn.Sequential(nn.Linear(self.dim, 256), nn.Tanh())
        self.attention_U = nn.Sequential(nn.Linear(self.dim, 256), nn.Sigmoid())
        self.attention_weights = nn.Linear(256, 1)
        
        self.concept_classifiers = nn.ModuleList([nn.Linear(self.dim, num_c) for num_c in num_classes_list])
        self.malignancy_classifier = nn.Linear(self.dim + bm_dim, 1)

    def forward(self, pb, pc, ubs, uv, bm):
        B = pb.size(0)
        feat_pb = F.adaptive_avg_pool2d(self.encoder(pb), (1,1)).squeeze(-1).squeeze(-1)
        feat_pc = F.adaptive_avg_pool2d(self.encoder(pc), (1,1)).squeeze(-1).squeeze(-1)
        
        bag_features = [feat_pb, feat_pc]
        valid_mask = [torch.ones(B, dtype=torch.bool, device=pb.device)] * 2
        
        for i in range(ubs.shape[1]):
            v_idx = uv[:, i] == 1
            u_b = ubs[:, i, :, :, :]
            feat_u = F.adaptive_avg_pool2d(self.encoder(u_b), (1,1)).squeeze(-1).squeeze(-1)
            padded_feat = torch.zeros_like(feat_u)
            if v_idx.any(): padded_feat[v_idx] = feat_u[v_idx]
            bag_features.append(padded_feat)
            valid_mask.append(v_idx)
            
        h = torch.stack(bag_features, dim=1) 
        v_mask = torch.stack(valid_mask, dim=1) 
        
        A_V, A_U = self.attention_V(h), self.attention_U(h)
        A = self.attention_weights(A_V * A_U)
        A = torch.softmax(A.masked_fill(v_mask.unsqueeze(-1) == 0, -1e4), dim=1)
        bag_feat = torch.sum(A * h, dim=1)
        
        concept_preds = [clf(bag_feat) for clf in self.concept_classifiers]
        mal_pred = self.malignancy_classifier(torch.cat([bag_feat, bm], dim=1))
        return concept_preds, mal_pred


class TransMIL_Baseline(nn.Module):
    def __init__(self, num_classes_list, bm_dim=10):
        super().__init__()
        self.encoder = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT).features
        self.dim = 768
        self.cls_token = nn.Parameter(torch.randn(1, 1, self.dim))
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=self.dim, nhead=8, dim_feedforward=self.dim*4, dropout=0.1, activation='gelu', batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        self.concept_classifiers = nn.ModuleList([nn.Linear(self.dim, num_c) for num_c in num_classes_list])
        self.malignancy_classifier = nn.Linear(self.dim + bm_dim, 1)

    def forward(self, pb, pc, ubs, uv, bm):
        B = pb.size(0)
        feat_pb = F.adaptive_avg_pool2d(self.encoder(pb), (1,1)).squeeze(-1).squeeze(-1)
        feat_pc = F.adaptive_avg_pool2d(self.encoder(pc), (1,1)).squeeze(-1).squeeze(-1)
        
        bag_features, valid_mask = [feat_pb, feat_pc], [torch.ones(B, dtype=torch.bool, device=pb.device)] * 2
        for i in range(ubs.shape[1]):
            v_idx = uv[:, i] == 1
            feat_u = F.adaptive_avg_pool2d(self.encoder(ubs[:, i]), (1,1)).squeeze(-1).squeeze(-1)
            padded_feat = torch.zeros_like(feat_u)
            if v_idx.any(): padded_feat[v_idx] = feat_u[v_idx]
            bag_features.append(padded_feat); valid_mask.append(v_idx)
            
        h = torch.stack(bag_features, dim=1)
        v_mask = torch.stack(valid_mask, dim=1)
        
        h = torch.cat((self.cls_token.expand(B, -1, -1), h), dim=1)
        cls_valid = torch.ones(B, 1, dtype=torch.bool, device=pb.device)
        padding_mask = ~(torch.cat((cls_valid, v_mask), dim=1))
        
        h = self.transformer(h, src_key_padding_mask=padding_mask)
        bag_feat = h[:, 0, :]
        
        concept_preds = [clf(bag_feat) for clf in self.concept_classifiers]
        mal_pred = self.malignancy_classifier(torch.cat([bag_feat, bm], dim=1))
        return concept_preds, mal_pred


class Fusion_GCN_Baseline(nn.Module):
    def __init__(self, num_classes_list, fusion_type='early', bm_dim=10):
        super().__init__()
        self.fusion_type = fusion_type
        if fusion_type == 'early':
            self.fusion_conv = nn.Conv2d(6, 3, kernel_size=1)
        elif fusion_type == 'late':
            self.fusion_conv = nn.Conv2d(768 * 2, 768, kernel_size=1)
            
        self.encoder = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT).features
        
        self.up_conv1 = nn.ConvTranspose2d(768, 384, 2, 2)
        self.up_conv2 = nn.ConvTranspose2d(384, 192, 2, 2)
        self.up_conv3 = nn.ConvTranspose2d(192, 96, 2, 2)
        self.up_conv4 = nn.ConvTranspose2d(96, 32, 4, 4) 
        self.seg_head = nn.Conv2d(32, 1, 1)

        self.aux_up_conv1 = nn.ConvTranspose2d(768, 384, 2, 2)
        self.aux_up_conv2 = nn.ConvTranspose2d(384, 192, 2, 2)
        self.aux_up_conv3 = nn.ConvTranspose2d(192, 96, 2, 2)
        self.aux_up_conv4 = nn.ConvTranspose2d(96, 32, 4, 4) 
        self.aux_seg_head = nn.Conv2d(32, 1, 1)
        
        self.mil_attn = nn.Sequential(nn.Linear(768, 256), nn.Tanh(), nn.Linear(256, 1))
        self.num_nodes = len(num_classes_list) + 1 
        self.adj_matrix = nn.Parameter(torch.rand(1, self.num_nodes, self.num_nodes))
        self.concept_generators = nn.ModuleList([nn.Sequential(nn.Dropout(p=0.5), nn.Linear(768, 128)) for _ in num_classes_list])
        self.global_generator = nn.Linear(768, 128)
        self.concept_classifiers = nn.ModuleList([nn.Linear(128, num_c) for num_c in num_classes_list])
        
        self.gcn1 = GCNLayer(128, 64)
        self.gcn2 = GCNLayer(64, 32)
        self.final_cls = nn.Linear(32 * self.num_nodes + bm_dim, 1)

    def forward(self, pb, pc, ubs, uv, bm):
        B = pb.size(0)
        if self.fusion_type == 'early':
            fused_spatial = self.encoder(self.fusion_conv(torch.cat([pb, pc], dim=1)))
        else:
            fused_spatial = self.fusion_conv(torch.cat([self.encoder(pb), self.encoder(pc)], dim=1))
            
        bag_features = [F.adaptive_avg_pool2d(fused_spatial, (1,1)).squeeze(-1).squeeze(-1)] 
        unpaired_spatial_feats = []
        for i in range(ubs.shape[1]):
            valid_idx = uv[:, i] == 1
            feat_u = self.encoder(ubs[:, i])
            feat_u_pooled = F.adaptive_avg_pool2d(feat_u, (1,1)).squeeze(-1).squeeze(-1)
            padded_feat = torch.zeros_like(feat_u_pooled)
            if valid_idx.any(): padded_feat[valid_idx] = feat_u_pooled[valid_idx]
            bag_features.append(padded_feat); unpaired_spatial_feats.append(feat_u)
                
        bag_tensor = torch.stack(bag_features, dim=1) 
        attn_weights = self.mil_attn(bag_tensor) 
        mask = torch.ones(B, bag_tensor.size(1), 1, device=bag_tensor.device)
        mask[:, 1:] = uv.unsqueeze(-1).float()
        attn_weights = torch.softmax(attn_weights.masked_fill(mask == 0, -1e4), dim=1)
        patient_global_feat = torch.sum(attn_weights * bag_tensor, dim=1) 
        
        seg_out_main = self.seg_head(self.up_conv4(self.up_conv3(self.up_conv2(self.up_conv1(fused_spatial)))))
        
        aux_stack = torch.stack(unpaired_spatial_feats, dim=1) 
        _, N, C, H_f, W_f = aux_stack.size()
        aux_out_flat = self.aux_seg_head(self.aux_up_conv4(self.aux_up_conv3(self.aux_up_conv2(self.aux_up_conv1(aux_stack.reshape(B*N, C, H_f, W_f))))))
        seg_out_aux = aux_out_flat.reshape(B, N, 1, aux_out_flat.size(2), aux_out_flat.size(3)) 
        
        node_features, concept_preds = [], []
        for i in range(len(self.concept_classifiers)):
            n_feat = self.concept_generators[i](patient_global_feat) 
            concept_preds.append(self.concept_classifiers[i](n_feat)); node_features.append(n_feat)
            
        node_features.append(self.global_generator(patient_global_feat))
        adj_norm = F.softmax(self.adj_matrix.expand(B, -1, -1), dim=-1)
        gcn_out = self.gcn2(self.gcn1(torch.stack(node_features, dim=1), adj_norm), adj_norm)     
        
        malignancy_pred = self.final_cls(torch.cat([gcn_out.view(B, -1), bm], dim=1))
        return seg_out_main, seg_out_aux, concept_preds, malignancy_pred


class MTANet_Baseline(nn.Module):
    def __init__(self, bm_dim=10):
        super().__init__()
        self.modal_adapt = nn.Conv2d(6, 3, kernel_size=1)
        resnet = models.resnet34(pretrained=True)
        
        self.encoder0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu) 
        self.encoder1 = nn.Sequential(resnet.maxpool, resnet.layer1)         
        self.encoder2 = resnet.layer2                                        
        self.encoder3 = resnet.layer3                                        
        self.encoder4 = resnet.layer4                                        

        self.dec4 = DecoderBlock(512, 256, 256)
        self.dec3 = DecoderBlock(256, 128, 128)
        self.dec2 = DecoderBlock(128, 64, 64)
        self.dec1 = DecoderBlock(64, 64, 64)
        self.seg_head = nn.Conv2d(64, 1, kernel_size=1)
        
        self.cls_attn = nn.Conv2d(512, 512, kernel_size=1)
        
        self.cls_head = nn.Sequential(
            nn.Linear(512 + bm_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, pb, pc, ubs, uv, bm):
        x = self.modal_adapt(torch.cat([pb, pc], dim=1))
        e0 = self.encoder0(x)
        e1 = self.encoder1(e0)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)

        d4 = self.dec4(e4, e3)
        d3 = self.dec3(d4, e2)
        d2 = self.dec2(d3, e1)
        d1 = self.dec1(d2, e0)
        seg_out = self.seg_head(F.interpolate(d1, scale_factor=2, mode='bilinear', align_corners=False))
        
        attn_weight = torch.sigmoid(self.cls_attn(e4)) 
        cls_feat_spatial = e4 * attn_weight + e4
        cls_pooled = F.adaptive_avg_pool2d(cls_feat_spatial, (1,1)).view(x.size(0), -1)
        
        cls_out = self.cls_head(torch.cat([cls_pooled, bm], dim=1))
        return seg_out, cls_out


class ACSNet_Baseline(nn.Module):
    def __init__(self, bm_dim=10):
        super().__init__()
        self.modal_adapt = nn.Conv2d(6, 3, kernel_size=1)
        resnet = models.resnet34(pretrained=True)
        self.encoder0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu) 
        self.encoder1 = nn.Sequential(resnet.maxpool, resnet.layer1)         
        self.encoder2 = resnet.layer2 
        self.encoder3 = resnet.layer3 
        self.encoder4 = resnet.layer4 

        self.gate4 = GateUnit(512)
        self.gate3 = GateUnit(256)
        
        self.dec4 = DecoderBlock(512, 256, 256)
        self.dec3 = DecoderBlock(256, 128, 128)
        self.dec2 = DecoderBlock(128, 64, 64)
        self.dec1 = DecoderBlock(64, 64, 64)
        self.seg_head = nn.Conv2d(64, 1, kernel_size=1)
        
        self.cls_head = nn.Sequential(
            nn.Linear(512 + bm_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, pb, pc, ubs, uv, bm):
        x = self.modal_adapt(torch.cat([pb, pc], dim=1))
        e0 = self.encoder0(x)
        e1 = self.encoder1(e0)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)

        d4 = self.dec4(self.gate4(e4), self.gate3(e3))
        d3 = self.dec3(d4, e2)
        d2 = self.dec2(d3, e1)
        d1 = self.dec1(d2, e0)
        seg_out = self.seg_head(F.interpolate(d1, scale_factor=2, mode='bilinear', align_corners=False))
        
        cls_pooled = F.adaptive_avg_pool2d(e4, (1,1)).view(x.size(0), -1)
        cls_out = self.cls_head(torch.cat([cls_pooled, bm], dim=1)) 
        return seg_out, cls_out


class NMTNet_Baseline(nn.Module):
    def __init__(self, bm_dim=10):
        super().__init__()
        self.modal_adapt = nn.Conv2d(6, 3, kernel_size=1)
        resnet = models.resnet34(pretrained=True)
        self.encoder0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.encoder1 = nn.Sequential(resnet.maxpool, resnet.layer1)
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3
        self.encoder4 = resnet.layer4

        self.dec4 = DecoderBlock(512, 256, 256)
        self.dec3 = DecoderBlock(256, 128, 128)
        self.dec2 = DecoderBlock(128, 64, 64)
        self.dec1 = DecoderBlock(64, 64, 64)
        self.seg_head = nn.Conv2d(64, 1, kernel_size=1)
        
        self.cls_head = nn.Sequential(
            nn.Linear(512 + bm_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, pb, pc, ubs, uv, bm):
        x = self.modal_adapt(torch.cat([pb, pc], dim=1))
        e0 = self.encoder0(x); e1 = self.encoder1(e0); e2 = self.encoder2(e1); e3 = self.encoder3(e2); e4 = self.encoder4(e3)

        d4 = self.dec4(e4, e3); d3 = self.dec3(d4, e2); d2 = self.dec2(d3, e1); d1 = self.dec1(d2, e0)
        seg_out = self.seg_head(F.interpolate(d1, scale_factor=2, mode='bilinear', align_corners=False))
        
        mask = torch.sigmoid(seg_out)
        mask_downsampled = F.interpolate(mask, size=e4.shape[-2:], mode='nearest')
        
        cls_feat_spatial = e4 * mask_downsampled
        cls_pooled = F.adaptive_avg_pool2d(cls_feat_spatial, (1,1)).view(x.size(0), -1)
        cls_out = self.cls_head(torch.cat([cls_pooled, bm], dim=1))
        return seg_out, cls_out


class RMTLNet_Baseline(nn.Module):
    def __init__(self, bm_dim=10):
        super().__init__()
        self.modal_adapt = nn.Conv2d(6, 3, kernel_size=1)
        resnet = models.resnet34(pretrained=True)
        self.encoder0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.encoder1 = nn.Sequential(resnet.maxpool, resnet.layer1)
        self.encoder2 = resnet.layer2; self.encoder3 = resnet.layer3; self.encoder4 = resnet.layer4

        self.dec4 = DecoderBlock(512, 256, 256); self.dec3 = DecoderBlock(256, 128, 128)
        self.dec2 = DecoderBlock(128, 64, 64); self.dec1 = DecoderBlock(64, 64, 64)
        self.seg_head = nn.Conv2d(64, 1, kernel_size=1)
        
        self.cls_head = nn.Sequential(
            nn.Linear(512 * 2 + bm_dim, 256), 
            nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 1)
        )

    def forward(self, pb, pc, ubs, uv, bm):
        x = self.modal_adapt(torch.cat([pb, pc], dim=1))
        e0 = self.encoder0(x); e1 = self.encoder1(e0); e2 = self.encoder2(e1); e3 = self.encoder3(e2); e4 = self.encoder4(e3)

        d4 = self.dec4(e4, e3); d3 = self.dec3(d4, e2); d2 = self.dec2(d3, e1); d1 = self.dec1(d2, e0)
        seg_out = self.seg_head(F.interpolate(d1, scale_factor=2, mode='bilinear', align_corners=False))
        
        mask_in = torch.sigmoid(seg_out)
        mask_in_down = F.interpolate(mask_in, size=e4.shape[-2:], mode='bilinear')
        mask_out_down = 1.0 - mask_in_down
        
        feat_in = (e4 * mask_in_down).sum(dim=(2, 3)) / (mask_in_down.sum(dim=(2, 3)) + 1e-6)
        feat_out = (e4 * mask_out_down).sum(dim=(2, 3)) / (mask_out_down.sum(dim=(2, 3)) + 1e-6)
        
        cls_feat = torch.cat([feat_in, feat_out, bm], dim=1)
        cls_out = self.cls_head(cls_feat)
        return seg_out, cls_out


class SAM_MTL_Baseline(nn.Module):
    def __init__(self, bm_dim=10):
        super().__init__()
        self.modal_adapt = nn.Conv2d(6, 3, kernel_size=1)
        self.vit = timm.create_model('vit_tiny_patch16_224', pretrained=True, img_size=256, in_chans=3)
        
        self.dec1 = DecoderBlock(in_ch=192, skip_ch=0, out_ch=128)
        self.dec2 = DecoderBlock(128, 0, 64)
        self.dec3 = DecoderBlock(64, 0, 32)
        self.seg_head = nn.Conv2d(32, 1, kernel_size=1)
        
        self.cls_head = nn.Sequential(
            nn.Linear(192 * 2 + bm_dim, 64),
            nn.ReLU(), nn.Linear(64, 1)
        )

    def forward(self, pb, pc, ubs, uv, bm):
        x = self.modal_adapt(torch.cat([pb, pc], dim=1))
        B = x.shape[0]
        vit_out = self.vit.patch_embed(x) 
        vit_out = torch.cat((self.vit.cls_token.expand(B, -1, -1), vit_out), dim=1)
        vit_out = self.vit.blocks(vit_out)
        vit_out = self.vit.norm(vit_out)
        
        cls_token_feat = vit_out[:, 0] 
        patch_feats = vit_out[:, 1:].transpose(1, 2).reshape(B, 192, 16, 16) 
        
        d1 = self.dec1(patch_feats, None); d2 = self.dec2(d1, None); d3 = self.dec3(d2, None)          
        seg_out = self.seg_head(F.interpolate(d3, scale_factor=2, mode='bilinear', align_corners=False))
        
        mask = torch.sigmoid(seg_out)
        mask_down = F.interpolate(mask, size=patch_feats.shape[-2:], mode='nearest')
        patch_pooled = (patch_feats * mask_down).sum(dim=(2, 3)) / (mask_down.sum(dim=(2, 3)) + 1e-6)
        
        cls_input = torch.cat([cls_token_feat, patch_pooled, bm], dim=1)
        cls_out = self.cls_head(cls_input)
        return seg_out, cls_out