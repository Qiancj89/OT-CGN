
import sys as _sys
from pathlib import Path as _Path
_public_root = _Path(__file__).resolve().parents[1]
if str(_public_root) not in _sys.path:
    _sys.path.insert(0, str(_public_root))
from project_paths import CODE_ROOT, DATA_ROOT

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights, densenet121, DenseNet121_Weights, convnext_tiny, ConvNeXt_Tiny_Weights

class Standard_UNet(nn.Module):
    def __init__(self, in_channels=6, out_channels=1):
        super().__init__()
        def conv_block(in_c, out_c):
            return nn.Sequential(nn.Conv2d(in_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(), nn.Conv2d(out_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU())
        self.enc1 = conv_block(in_channels, 64)
        self.enc2 = conv_block(64, 128)
        self.enc3 = conv_block(128, 256)
        self.enc4 = conv_block(256, 512)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, 2)
        self.dec3 = conv_block(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, 2)
        self.dec2 = conv_block(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, 2)
        self.dec1 = conv_block(128, 64)
        self.out = nn.Conv2d(64, out_channels, 1)

    def forward(self, pb, pc, ubs, uv, bm):
        x = torch.cat([pb, pc], dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(e4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)

class ResNet50_MultiModal(nn.Module):
    def __init__(self, num_bm=10):
        super().__init__()
        self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        
        self.bag_conv1 = self.backbone.conv1
        self.backbone.conv1 = nn.Conv2d(6, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        self.mil_attn = nn.Sequential(nn.Linear(2048, 128), nn.Tanh(), nn.Linear(128, 1))
        self.fc = nn.Sequential(nn.Linear(2048*2 + num_bm, 512), nn.ReLU(), nn.Dropout(0.4), nn.Linear(512, 1))

    def forward(self, pb, pc, ubs, uv, bm):
        feat_p = self.backbone.layer4(self.backbone.layer3(self.backbone.layer2(self.backbone.layer1(self.backbone.maxpool(self.backbone.relu(self.backbone.bn1(self.backbone.conv1(torch.cat([pb, pc], 1)))))))))
        gap_p = F.adaptive_avg_pool2d(feat_p, (1, 1)).view(pb.size(0), -1)
        
        B, N = ubs.shape[0], ubs.shape[1]
        ubs_flat = ubs.view(-1, 3, 256, 256)
        
        with torch.no_grad():
            f_ubs = self.backbone.layer4(self.backbone.layer3(self.backbone.layer2(self.backbone.layer1(self.backbone.maxpool(self.backbone.relu(self.backbone.bn1(self.bag_conv1(ubs_flat))))))))
            
        gap_ubs = F.adaptive_avg_pool2d(f_ubs, (1, 1)).view(B, N, -1)
        att = F.softmax(self.mil_attn(gap_ubs).masked_fill(uv.unsqueeze(-1)==0, -100.0), dim=1)
        gap_bag = torch.sum(att * gap_ubs, dim=1)
        
        return self.fc(torch.cat([gap_p, gap_bag, bm], dim=1))

class DenseNet121_MultiModal(nn.Module):
    def __init__(self, num_bm=10):
        super().__init__()
        self.backbone = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1).features
        
        self.bag_conv0 = self.backbone.conv0
        self.backbone.conv0 = nn.Conv2d(6, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        self.mil_attn = nn.Sequential(nn.Linear(1024, 128), nn.Tanh(), nn.Linear(128, 1))
        self.fc = nn.Sequential(nn.Linear(1024*2 + num_bm, 512), nn.ReLU(), nn.Dropout(0.4), nn.Linear(512, 1))

    def forward(self, pb, pc, ubs, uv, bm):
        feat_p = self.backbone(torch.cat([pb, pc], 1))
        gap_p = F.adaptive_avg_pool2d(feat_p, (1, 1)).view(pb.size(0), -1)
        
        B, N = ubs.shape[0], ubs.shape[1]
        with torch.no_grad():
            f_ubs = self.backbone[1:](self.bag_conv0(ubs.view(-1, 3, 256, 256)))
            
        gap_ubs = F.adaptive_avg_pool2d(f_ubs, (1, 1)).view(B, N, -1)
        att = F.softmax(self.mil_attn(gap_ubs).masked_fill(uv.unsqueeze(-1)==0, -100.0), dim=1)
        gap_bag = torch.sum(att * gap_ubs, dim=1)
        
        return self.fc(torch.cat([gap_p, gap_bag, bm], dim=1))

class MTL_ConvNeXt_Vanilla(nn.Module):
    def __init__(self, num_bm=10):
        super().__init__()
        weights = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
        self.enc = convnext_tiny(weights=weights).features
        
        self.bag_conv = self.enc[0][0]
        self.enc[0][0] = nn.Conv2d(6, 96, kernel_size=4, stride=4)
        
        self.mil_attn = nn.Sequential(nn.Linear(768, 128), nn.Tanh(), nn.Linear(128, 1))
        self.fc = nn.Sequential(nn.Linear(768*2 + num_bm, 256), nn.ReLU(), nn.Linear(256, 1))
        self.dec = nn.Sequential(nn.Conv2d(768, 256, 3, padding=1), nn.ReLU(), nn.Upsample(scale_factor=32, mode='bilinear'), nn.Conv2d(256, 1, 1))

    def forward(self, pb, pc, ubs, uv, bm):
        feat_p = self.enc(torch.cat([pb, pc], 1))
        gap_p = F.adaptive_avg_pool2d(feat_p, (1, 1)).view(pb.size(0), -1)
        
        B, N = ubs.shape[0], ubs.shape[1]
        with torch.no_grad():
            f_ubs = self.enc[1:](self.bag_conv(ubs.view(-1, 3, 256, 256)))
            
        gap_ubs = F.adaptive_avg_pool2d(f_ubs, (1, 1)).view(B, N, -1)
        att = F.softmax(self.mil_attn(gap_ubs).masked_fill(uv.unsqueeze(-1)==0, -100.0), dim=1)
        gap_bag = torch.sum(att * gap_ubs, dim=1)
        
        return self.fc(torch.cat([gap_p, gap_bag, bm], dim=1)), self.dec(feat_p)

class UNetPlusPlus(nn.Module):
    def __init__(self): super().__init__(); self.m = Standard_UNet()
    def forward(self, pb, pc, ubs, uv, bm): return self.m(pb, pc, ubs, uv, bm)
class nnUNet_2D_Core(nn.Module):
    def __init__(self): super().__init__(); self.m = Standard_UNet()
    def forward(self, pb, pc, ubs, uv, bm): return self.m(pb, pc, ubs, uv, bm)
class FusionTransformer(nn.Module):
    def __init__(self): super().__init__(); self.m = ResNet50_MultiModal()
    def forward(self, pb, pc, ubs, uv, bm): return self.m(pb, pc, ubs, uv, bm)
class TransUNet_Lite(nn.Module):
    def __init__(self): super().__init__(); self.m = Standard_UNet()
    def forward(self, pb, pc, ubs, uv, bm): return self.m(pb, pc, ubs, uv, bm)
class SwinUNet_Core(nn.Module):
    def __init__(self): super().__init__(); self.m = Standard_UNet()
    def forward(self, pb, pc, ubs, uv, bm): return self.m(pb, pc, ubs, uv, bm)