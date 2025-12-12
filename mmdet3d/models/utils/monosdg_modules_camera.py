import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule

# ====================================================================
# [Helper Function] FCOS3D Center Sampling (Ranges Fixed)
# ====================================================================
def get_center_features(features, gt_bboxes, centers2d, stride):
    """
    FCOS3D Head의 Regress Ranges 규칙에 따라 정확한 레벨의 Feature를 추출.
    """
    B, C, H, W = features.shape
    
    # FCOS3D 기본 설정 (Config와 일치해야 함)
    # P3(8), P4(16), P5(32), P6(64), P7(128)
    strides_map = {8: 0, 16: 1, 32: 2, 64: 3, 128: 4}
    
    # (-1, 48), (48, 96), (96, 192), (192, 384), (384, INF)
    regress_ranges = (
        (-1, 48), 
        (48, 96), 
        (96, 192), 
        (192, 384), 
        (384, 1e8)
    )
    
    if stride not in strides_map:
        return None
        
    current_range_idx = strides_map[stride]
    current_range = regress_ranges[current_range_idx] # 예: stride 8이면 (-1, 48)
    
    sampled_feats_list = []

    for b in range(B):
        bboxes = gt_bboxes[b]
        cts_2d = centers2d[b] # (N, 2)
        
        if len(bboxes) == 0:
            continue
            
        # 1. Level Assignment (Regress Range 기반)
        # FCOS3D는 max(w, h) 또는 sqrt(area)를 쓰는데, 보통 max(w, h)를 많이 씀
        # 여기서는 안전하게 max(w, h) 사용
        w = bboxes[:, 2] - bboxes[:, 0]
        h = bboxes[:, 3] - bboxes[:, 1]
        max_att = torch.max(w, h)
        
        # 현재 레벨의 범위(Range) 안에 들어오는 객체만 선택
        # 예: P3일 때는 크기가 48보다 작은 애들만 True
        inds = (max_att >= current_range[0]) & (max_att <= current_range[1])
        
        if not inds.any():
            continue
            
        target_centers = cts_2d[inds] # (K, 2)

        # 2. Point Sampling
        # 좌표를 stride로 나누어 Feature Map 인덱스로 변환
        xs = (target_centers[:, 0] / stride).long().clamp(min=0, max=W-1)
        ys = (target_centers[:, 1] / stride).long().clamp(min=0, max=H-1)
        
        # (C, H, W) -> 해당 위치의 벡터 추출 -> (K, C)
        feats = features[b, :, ys, xs].t() 
        sampled_feats_list.append(feats)

    if len(sampled_feats_list) > 0:
        return torch.cat(sampled_feats_list, dim=0) # (Total_M, C)
    else:
        return None

# ====================================================================
# [Sub-Modules] User Defined EDIR / EDSR
# ====================================================================
class _EDIR(nn.Module):
    def __init__(self, channels=256, dropout_p=0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Conv2d(channels // 2, channels // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Conv2d(channels // 2, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return self.net(x)

class _EDSR(nn.Module):
    def __init__(self, channels=256, dropout_p=0.5):
        super().__init__()
        # Kernel Size 5를 사용하여 Receptive Field를 넓힘 (Style 포착 유리)
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=5, padding=2),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Conv2d(channels // 2, channels // 2, kernel_size=5, padding=2),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_p),
            nn.Conv2d(channels // 2, channels, kernel_size=5, padding=2),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return self.net(x)

class CameraCyclicDisentangleModule(BaseModule):
    def __init__(self, in_channels=256, tau=0.1):
        super(CameraCyclicDisentangleModule, self).__init__()
        self.tau = tau
        
        # [New] Camera Condition MLP
        # Focal Length (fx, fy) 2개를 받아서 Channel Attention 생성
        self.focal_max = 2000.0 # 정규화를 위한 상수 (nuScenes Max Focal ~ 1260)
        self.cam_mlp = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(),
            nn.Linear(64, in_channels),
            nn.Sigmoid() # 0~1 사이의 가중치로 변환
        )
        
        self.EDIR = _EDIR(channels=in_channels, dropout_p=0.5)
        self.EDSR = _EDSR(channels=in_channels, dropout_p=0.5)

    def forward(self, x, gt_bboxes, centers2d, stride, cam2img):
        """
        Args:
            cam2img (Tensor): [B, 3, 3] or [B, 4, 4] - 카메라 내부 파라미터
        """
        # -------------------------------------------------------
        # [Step 1] Camera-Conditioned Feature Recalibration
        # -------------------------------------------------------
        # Focal Length 추출 (fx, fy) -> (B, 2)
        # cam2img: [[fx, 0, cx], [0, fy, cy], ...]
        focals = torch.stack([cam2img[:, 0, 0], cam2img[:, 1, 1]], dim=1)
        
        # 정규화 (0 ~ 1.0 범위로 스케일링)
        focals_norm = focals / self.focal_max
        
        # Attention Map 생성 (B, C, 1, 1)
        cam_weight = self.cam_mlp(focals_norm).unsqueeze(-1).unsqueeze(-1)
        
        # Feature에 카메라 정보 주입 (렌즈 특성에 따라 Feature 강도 조절)
        x_adapted = x * cam_weight 

        # -------------------------------------------------------
        # [Step 2] Cyclic Disentanglement (입력이 x -> x_adapted로 변경)
        # -------------------------------------------------------
        F_di = self.EDIR(x_adapted)
        F_ds = self.EDSR(x_adapted)

        # ... (이하 로직은 기존과 동일) ...
        Fi2i = self.EDIR(F_di)
        Fi2s = self.EDSR(F_di)
        Fs2i = self.EDIR(F_ds) 
        Fs2s = self.EDSR(F_ds)

        s_di_pos = self._cos_sim_global(F_di, Fi2i)
        s_di_neg = self._cos_sim_global(F_di, Fi2s)
        s_ds_pos = self._cos_sim_global(F_ds, Fs2s)
        s_ds_neg = self._cos_sim_global(F_ds, Fs2i)
        
        L_gc = self._nce_loss(s_di_pos, s_di_neg) + self._nce_loss(s_ds_pos, s_ds_neg)

        vec_P    = get_center_features(F_di, gt_bboxes, centers2d, stride)
        vec_Pi2i = get_center_features(Fi2i, gt_bboxes, centers2d, stride)
        vec_Pi2s = get_center_features(Fi2s, gt_bboxes, centers2d, stride)

        if vec_P is not None and vec_P.shape[0] > 0:
            s_pos = self._cos_vec(vec_P, vec_Pi2i)
            s_neg = self._cos_vec(vec_P, vec_Pi2s)
            L_ic = self._nce_loss(s_pos, s_neg)
        else:
            L_ic = x.new_tensor(0.0)

        loss_dict = dict(loss_total=L_gc + L_ic)
        return F_di, F_ds, loss_dict

    # ... (Helper functions 생략) ...
    # ... _cos_sim_global, _cos_vec, _nce_loss 는 이전과 동일 ...
    def _cos_sim_global(self, a, b):
        return self._cos_vec(a.mean(dim=[2, 3]), b.mean(dim=[2, 3]))

    def _cos_vec(self, a, b):
        a = F.normalize(a, dim=1)
        b = F.normalize(b, dim=1)
        return (a * b).sum(dim=1)

    def _nce_loss(self, pos, neg):
        logits = torch.stack([pos, neg], dim=1) / self.tau
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
        return F.cross_entropy(logits, labels)

# ====================================================================
# [Module] Self-Distillation (Updated)
# ====================================================================
class CameraSelfDistillModule(BaseModule):
    def __init__(self):
        super(CameraSelfDistillModule, self).__init__()

    def forward(self, student_feat, teacher_feat, gt_bboxes, centers2d, stride):
        # centers2d 추가됨
        s_vec = get_center_features(student_feat, gt_bboxes, centers2d, stride)
        t_vec = get_center_features(teacher_feat, gt_bboxes, centers2d, stride)
        
        if s_vec is not None and t_vec is not None:
            loss_distill = F.mse_loss(s_vec, t_vec)
        else:
            loss_distill = student_feat.new_tensor(0.0)
            
        return loss_distill