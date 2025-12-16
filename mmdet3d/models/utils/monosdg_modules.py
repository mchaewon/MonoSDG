import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmengine.model import BaseModule

# ====================================================================
# [Helper Function] FCOS3D Center Sampling (Ranges Fixed)
# ====================================================================
def get_center_features(features, gt_bboxes, centers2d, stride, regress_ranges):
    """
    FCOS3D Head의 Logic(get_target)과 동일한 기준으로 Feature를 추출.
    
    Args:
        features (Tensor): (B, C, H, W) Feature map
        gt_bboxes (list[Tensor]): Batch별 GT Bboxes [(N, 4), ...]
        centers2d (list[Tensor]): Batch별 GT Projected Centers [(N, 2), ...]
        stride (int): 현재 Feature Map의 Stride (8, 16, 32, 64, 128)
        regress_ranges (tuple): FCOS3D Head로부터 전달받은 범위 설정값
                                e.g. ((-1, 64), (64, 128), ...)
    """
    B, C, H, W = features.shape
    
    # Stride Map (Config에 따라 달라질 수 있으나 보통 고정)
    strides_map = {8: 0, 16: 1, 32: 2, 64: 3, 128: 4}
    
    if stride not in strides_map:
        return None
        
    # 1. 현재 Stride에 해당하는 Range 가져오기 (Head와 동기화된 값)
    current_range_idx = strides_map[stride]
    min_range, max_range = regress_ranges[current_range_idx] 
    
    sampled_feats_list = []

    for b in range(B):
        bboxes = gt_bboxes[b]      # (N, 4) -> (x1, y1, x2, y2)
        cts_2d = centers2d[b]      # (N, 2) -> (cx, cy)
        
        if len(bboxes) == 0:
            continue
            
        # =================================================================
        # [핵심 수정] FCOS3D get_target 로직과 100% 일치시키기
        # 기존: max(w, h) -> 수정: max_regress_distance (l, t, r, b 중 최대)
        # =================================================================
        
        # 2. 중심점(cts_2d)에서 BBox 4면까지의 거리 계산 (FCOS 스타일)
        # left = x - x1, right = x2 - x
        # top = y - y1, bottom = y2 - y
        l = cts_2d[:, 0] - bboxes[:, 0]
        t = cts_2d[:, 1] - bboxes[:, 1]
        r = bboxes[:, 2] - cts_2d[:, 0]
        b = bboxes[:, 3] - cts_2d[:, 1]
        
        # (N, 4) 형태로 stack 후, 각 객체별 최대 거리 계산
        regress_distances = torch.stack([l, t, r, b], dim=1)
        max_regress_distance = regress_distances.max(dim=1)[0] # (N,)
        
        # 3. Level Assignment (Range Check)
        # FCOS3D Head가 "이 객체는 이 레벨에서 맡아라"라고 판단하는 기준
        inds = (max_regress_distance >= min_range) & (max_regress_distance <= max_range)
        
        # 해당 레벨에 맞는 객체가 없으면 스킵
        if not inds.any():
            continue
            
        valid_centers = cts_2d[inds] # (K, 2)

        # 4. Point Sampling
        # 좌표를 stride로 나누어 Feature Map 인덱스로 변환 (Clamp로 안전장치)
        xs = (valid_centers[:, 0] / stride).long().clamp(min=0, max=W-1)
        ys = (valid_centers[:, 1] / stride).long().clamp(min=0, max=H-1)
        
        # (C, H, W) -> (K, C) 추출
        # features[b]: (C, H, W) -> [:, ys, xs]: (C, K) -> transpose: (K, C)
        feats = features[b, :, ys, xs].t() 
        sampled_feats_list.append(feats)

    if len(sampled_feats_list) > 0:
        return torch.cat(sampled_feats_list, dim=0) # (Total_M, C)
    else:
        return None
# ====================================================================
# [Sub-Modules] User Defined EDIR / EDSR
# ====================================================================
# class _EDIR(nn.Module):
#     def __init__(self, channels=256, dropout_p=0.5):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Conv2d(channels, channels // 2, kernel_size=3, padding=1),
#             nn.BatchNorm2d(channels // 2),
#             nn.ReLU(inplace=True),
#             nn.Dropout(p=dropout_p),
#             nn.Conv2d(channels // 2, channels // 2, kernel_size=3, padding=1),
#             nn.BatchNorm2d(channels // 2),
#             nn.ReLU(inplace=True),
#             nn.Dropout(p=dropout_p),
#             nn.Conv2d(channels // 2, channels, kernel_size=3, padding=1),
#             nn.BatchNorm2d(channels),
#         )

#     def forward(self, x):
#         return self.net(x)

# class _EDSR(nn.Module):
#     def __init__(self, channels=256, dropout_p=0.5):
#         super().__init__()
#         # Kernel Size 5를 사용하여 Receptive Field를 넓힘 (Style 포착 유리)
#         self.net = nn.Sequential(
#             nn.Conv2d(channels, channels // 2, kernel_size=5, padding=2),
#             nn.BatchNorm2d(channels // 2),
#             nn.ReLU(inplace=True),
#             nn.Dropout(p=dropout_p),
#             nn.Conv2d(channels // 2, channels // 2, kernel_size=5, padding=2),
#             nn.BatchNorm2d(channels // 2),
#             nn.ReLU(inplace=True),
#             nn.Dropout(p=dropout_p),
#             nn.Conv2d(channels // 2, channels, kernel_size=5, padding=2),
#             nn.BatchNorm2d(channels),
#         )

#     def forward(self, x):
#         return self.net(x)
class _EDIR(nn.Module):
    def __init__(self, channels=256, dropout_p=0.0): # 작은 배치에서 Dropout도 위험할 수 있어 0 추천 (또는 낮게)
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(channels // 2, affine=True), 
            nn.ReLU(inplace=True),
            
            nn.Conv2d(channels // 2, channels // 2, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(channels // 2, affine=True), 
            nn.ReLU(inplace=True),
            
            nn.Conv2d(channels // 2, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(channels, affine=True), 
        )

    def forward(self, x):
        return self.net(x)

# ====================================================================
# [Sub-Module 2] EDSR (Style: Group Norm 사용)
# 이유: Batch Size 1에서도 동작하며, Channel 그룹별 통계를 사용하여 Style 정보 유지
# ====================================================================
class _EDSR(nn.Module):
    def __init__(self, channels=256, dropout_p=0.0, use_large_kernel=True):
        super().__init__()

        k, p = (5, 2) if use_large_kernel else (3, 1)
        
        # GroupNorm 설정: 보통 채널 32개당 1그룹, 혹은 32그룹 등으로 설정
        # 여기서는 num_groups=32를 기본으로 사용 (256채널 기준 적절)
        num_groups = 32 

        self.net = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=k, padding=p, bias=False),
            nn.GroupNorm(num_groups, channels // 2), 
            nn.ReLU(inplace=True),
            # nn.Dropout(p=dropout_p),
            
            nn.Conv2d(channels // 2, channels // 2, kernel_size=k, padding=p, bias=False),
            nn.GroupNorm(num_groups, channels // 2), 
            nn.ReLU(inplace=True),
            
            nn.Conv2d(channels // 2, channels, kernel_size=k, padding=p, bias=False),
            nn.GroupNorm(num_groups, channels), 
        )

    def forward(self, x):
        return self.net(x)

# ====================================================================
# [Module] Cyclic Disentangle (Updated)
# ====================================================================
# class CyclicDisentangleModule(BaseModule):
#     def __init__(self, in_channels=256, tau=0.1, regress_ranges=None):
#         super(CyclicDisentangleModule, self).__init__()
#         self.tau = tau
        
#         # User Defined EDIR/EDSR (이전 코드와 동일)
#         self.EDIR = _EDIR(channels=in_channels, dropout_p=0.3)
#         self.EDSR = _EDSR(channels=in_channels, dropout_p=0.5)
#         self.regress_ranges=regress_ranges

#     def forward(self, x, gt_bboxes, centers2d, stride):
#         # 1. Cyclic Disentanglement
#         F_di = self.EDIR(x)
#         print(f'F_di shape : {F_di.shape}')
#         F_ds = self.EDSR(x)
#         print(f'F_ds shape : {F_ds.shape}')

#         Fi2i = self.EDIR(F_di)
#         Fi2s = self.EDSR(F_di)
#         Fs2i = self.EDIR(F_ds) 
#         Fs2s = self.EDSR(F_ds)

#         # 2. L_gc
#         s_di_pos = self._cos_sim_global(F_di, Fi2i)
#         s_di_neg = self._cos_sim_global(F_di, Fi2s)
#         s_ds_pos = self._cos_sim_global(F_ds, Fs2s)
#         s_ds_neg = self._cos_sim_global(F_ds, Fs2i)
        
#         L_gc = self._nce_loss(s_di_pos, s_di_neg) + self._nce_loss(s_ds_pos, s_ds_neg)

#         # 3. L_ic (Updated with centers2d)
#         vec_P    = get_center_features(F_di, gt_bboxes, centers2d, stride, regress_ranges=self.regress_ranges)
#         vec_Pi2i = get_center_features(Fi2i, gt_bboxes, centers2d, stride, regress_ranges=self.regress_ranges)
#         vec_Pi2s = get_center_features(Fi2s, gt_bboxes, centers2d, stride, regress_ranges=self.regress_ranges)

#         if vec_P is not None and vec_P.shape[0] > 0:
#             s_pos = self._cos_vec(vec_P, vec_Pi2i)
#             s_neg = self._cos_vec(vec_P, vec_Pi2s)
#             L_ic = self._nce_loss(s_pos, s_neg)
#         else:
#             L_ic = x.new_tensor(0.0)

#         loss_dict = dict(loss_total=L_gc + L_ic)
#         return F_di, F_ds, loss_dict

class CyclicDisentangleModule(BaseModule):
    def __init__(self, in_channels=256, tau=1.0, regress_ranges=None):
        super().__init__()
        self.tau = tau
        
        # [중요] Config 동기화
        if regress_ranges is None:
            # 기본값 (FCOS3D Default)
            self.regress_ranges = ((-1, 64), (64, 128), (128, 256), (256, 512), (512, 1e8))
        else:
            self.regress_ranges = regress_ranges

        # 1. Content Extractor (EDIR)
        # Content 추출 방식은 크기에 상관없이 비슷하므로 "가중치 공유"가 효율적입니다.
        self.EDIR = _EDIR(channels=in_channels, dropout_p=0.1)

        # 2. Style Extractor (EDSR) - Split Strategy
        # Large Scale (P3, P4, P5): Kernel 5 사용 (넓은 시야)
        self.EDSR_high_res = _EDSR(channels=in_channels, dropout_p=0.5, use_large_kernel=True)
        
        # Small Scale (P6, P7): Kernel 3 사용 (정보 보존)
        self.EDSR_low_res  = _EDSR(channels=in_channels, dropout_p=0.5, use_large_kernel=False)

        self.fusion_conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(in_channels), # Fusion 후에는 분포를 다시 맞춰주는 게 좋음
            nn.ReLU(inplace=True)
        )

    def forward(self, x, gt_bboxes, centers2d, stride):
        
        # -------------------------------------------------------
        # 2. Adaptive Module Selection
        # -------------------------------------------------------
        # Content(Invariant)는 공유된 모듈 사용
        F_di = self.EDIR(x)

        # Style(Specific)은 Stride(Level)에 따라 다른 모듈 선택
        if stride < 64: # P3(8), P4(16), P5(32) -> High Res
            F_ds = self.EDSR_high_res(x)
            
            # Cyclic Step에서도 동일한 모듈 사용
            # Style -> Style
            Fs2s = self.EDSR_high_res(F_ds)
            # Content -> Style (Negative)
            Fi2s = self.EDSR_high_res(F_di)
            
        else: # P6(64), P7(128) -> Low Res
            F_ds = self.EDSR_low_res(x)
            
            # Cyclic Step
            Fs2s = self.EDSR_low_res(F_ds)
            Fi2s = self.EDSR_low_res(F_di)

        # Content -> Content (Positive)
        Fi2i = self.EDIR(F_di)
        # Style -> Content (Negative)
        Fs2i = self.EDIR(F_ds)

        # -------------------------------------------------------
        # 3. Loss Calculation (L_gc)
        # -------------------------------------------------------
        s_di_pos = self._cos_sim_global(F_di, Fi2i)
        s_di_neg = self._cos_sim_global(F_di, Fi2s)
        s_ds_pos = self._cos_sim_global(F_ds, Fs2s)
        s_ds_neg = self._cos_sim_global(F_ds, Fs2i)
        
        L_gc = self._nce_loss(s_di_pos, s_di_neg) + self._nce_loss(s_ds_pos, s_ds_neg)

        # -------------------------------------------------------
        # 4. Loss Calculation (L_ic) with Range Filtering
        # -------------------------------------------------------
        # 수정된 get_center_features 함수 호출 (regress_ranges 전달 필수!)
        vec_P = get_center_features(
            F_di, gt_bboxes, centers2d, stride, self.regress_ranges
        )
        # 비교군들도 동일한 위치에서 샘플링해야 하므로, vec_P를 뽑을 때 쓴 인덱스가 필요하지만,
        # 편의상 동일 함수를 호출 (내부 로직이 Deterministic하므로 같음)
        
        if vec_P is not None and vec_P.shape[0] > 0:
            vec_Pi2i = get_center_features(Fi2i, gt_bboxes, centers2d, stride, self.regress_ranges)
            vec_Pi2s = get_center_features(Fi2s, gt_bboxes, centers2d, stride, self.regress_ranges)
            
            s_pos = self._cos_vec(vec_P, vec_Pi2i)
            s_neg = self._cos_vec(vec_P, vec_Pi2s)
            L_ic = self._nce_loss(s_pos, s_neg)
        else:
            L_ic = x.new_tensor(0.0)

        # 복원 loss : F_di와 F_ds가 합쳤을땐 원본 feature와 동일해야 함.
        f_cat = torch.cat([F_di, F_ds], dim=1)
        recon_feat = self.fusion_conv(f_cat)

        L_recon = F.mse_loss(recon_feat, x)

        loss_dict = dict(
            loss_cyclic=(L_gc + L_ic), # 기존 Loss
            loss_recon=L_recon * 1.0   # 신규 Loss (가중치 5.0)
        )
        print(f"Cyclic Raw: {loss_cyclic.item():.5f}, Recon Raw: {L_recon.item():.5f}")
        
        return recon_feat, F_di ,loss_dict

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
                 local_weight=1.0,
                 regress_ranges=None):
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
        if regress_ranges is None:
             # 기본값 (혹은 에러 발생시키기)
             self.regress_ranges = ((-1, 64), (64, 128), (128, 256), (256, 512), (512, 1e8))
        else:
             self.regress_ranges = regress_ranges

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
        
        s_vec = get_center_features(student_transformed, gt_bboxes,centers2d, stride, self.regress_ranges)
        t_vec = get_center_features(teacher_feat, gt_bboxes,centers2d, stride, self.regress_ranges)
        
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