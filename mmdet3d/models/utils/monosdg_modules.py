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

# ====================================================================
# [Module] Cyclic Disentangle (Updated)
# ====================================================================
class CyclicDisentangleModule(BaseModule):
    def __init__(self, in_channels=256, tau=0.1):
        super(CyclicDisentangleModule, self).__init__()
        self.tau = tau
        
        # User Defined EDIR/EDSR (이전 코드와 동일)
        self.EDIR = _EDIR(channels=in_channels, dropout_p=0.3)
        self.EDSR = _EDSR(channels=in_channels, dropout_p=0.5)

    def forward(self, x, gt_bboxes, centers2d, stride):
        # 1. Cyclic Disentanglement
        F_di = self.EDIR(x)
        F_ds = self.EDSR(x)

        Fi2i = self.EDIR(F_di)
        Fi2s = self.EDSR(F_di)
        Fs2i = self.EDIR(F_ds) 
        Fs2s = self.EDSR(F_ds)

        # 2. L_gc
        s_di_pos = self._cos_sim_global(F_di, Fi2i)
        s_di_neg = self._cos_sim_global(F_di, Fi2s)
        s_ds_pos = self._cos_sim_global(F_ds, Fs2s)
        s_ds_neg = self._cos_sim_global(F_ds, Fs2i)
        
        L_gc = self._nce_loss(s_di_pos, s_di_neg) + self._nce_loss(s_ds_pos, s_ds_neg)

        # 3. L_ic (Updated with centers2d)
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

class SelfDistillModule(BaseModule):
    def __init__(self, 
                 in_channels=256, 
                 num_levels=5, 
                 global_weight=1.0, 
                 local_weight=1.0):
        """
        Args:
            in_channels (int): Feature Map의 채널 수 (FCOS3D는 보통 256)
            num_levels (int): FPN 레벨 개수 (P3~P7이면 5개)
            global_weight (float): Global Loss 가중치
            local_weight (float): Local Loss 가중치
        """
        super(SelfDistillModule, self).__init__()
        
        self.global_weight = global_weight
        self.local_weight = local_weight

        # 각 레벨별로 Student(Raw) -> Teacher(Content) 매핑을 위한 Adapter
        # Main 코드에 있던 self.distill_adapters를 여기로 가져옴
        self.adapters = nn.ModuleList([
            nn.Conv2d(in_channels, in_channels, kernel_size=1)
            for _ in range(num_levels)
        ])

    def forward(self, student_feat, teacher_feat, level_idx, gt_bboxes, centers2d, stride):
        """
        Args:
            student_feat: Raw Feature (Student)
            teacher_feat: Content Feature (Teacher) - 이미 detach() 된 상태 권장
            level_idx: 현재 FPN Level Index (Adapter 선택용)
            centers2d_list: GT 객체 중심 좌표 리스트
            stride: 현재 Feature Map의 Stride
        """
        
        # 1. Adapter 적용 (Raw -> Content Space Projection)
        student_transformed = self.adapters[level_idx](student_feat)
        
        # -----------------------------
        # (1) Global Loss (전체 맵)
        # -----------------------------
        # 배경을 포함한 전체 도메인 스타일 제거
        loss_global = F.mse_loss(student_transformed, teacher_feat)

        # -----------------------------
        # (2) Local Loss (객체 중심)
        # -----------------------------
        # 객체의 핵심 정보 보존
        #features, gt_bboxes, centers2d, stride
        
        s_vec = get_center_features(student_transformed, gt_bboxes,centers2d, stride)
        t_vec = get_center_features(teacher_feat, gt_bboxes,centers2d, stride)
        
        loss_local = 0.0
        # GT가 하나라도 있을 때만 계산
        if s_vec is not None and t_vec is not None:
            loss_local = F.mse_loss(s_vec, t_vec)
        else:
            # GT가 없는 경우 0.0 텐서 생성 (Graph 끊김 방지)
            loss_local = student_transformed.new_tensor(0.0)

        # 3. Weighted Sum
        total_loss = (loss_global * self.global_weight) + (loss_local * self.local_weight)
        
        return total_loss