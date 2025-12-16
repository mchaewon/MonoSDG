# import torch
# import copy
# from mmdet.models import DETECTORS
# from mmdet3d.models.detectors.fcos_mono3d import FCOSMono3D
# from mmdet3d.models.utils import (
#     CyclicDisentangleModule, SelfDistillModule, 
#     CameraCyclicDisentangleModule, CameraSelfDistillModule
# )

# @DETECTORS.register_module()
# class MonoSDG(FCOSMono3D):
#     def __init__(self,
#                  backbone,
#                  neck,
#                  bbox_head,
#                  train_cfg=None,
#                  test_cfg=None,
#                  pretrained=None,
#                  use_cyclic=True,
#                  use_distill=True,
#                  use_camera_condition=False,
#                  cyclic_loss_weight=0.1,   # Config에서 조절 가능하게 추가
#                  distill_loss_weight=0.05, # Config에서 조절 가능하게 추가
#                  **kwargs):
#         super(MonoSDG, self).__init__(
#             backbone, neck, bbox_head, train_cfg, test_cfg, pretrained, **kwargs)
        
#         self.use_cyclic = use_cyclic
#         self.use_distill = use_distill
#         self.cyclic_weight = cyclic_loss_weight
#         self.distill_weight = distill_loss_weight

#         # 1. Cyclic Module
#         if self.use_cyclic:
#             self.cyclic_module = CyclicDisentangleModule(in_channels=256)
            
#         # 2. Self-Distill Module & Teacher
#         if self.use_distill:
#             self.distill_module = SelfDistillModule()
#             self.teacher = copy.deepcopy(self)
#             for param in self.teacher.parameters():
#                 param.requires_grad = False
#             self.teacher.eval()
#             self.momentum = 0.999 # EMA Momentum

#         self.fpn_strides = [8, 16, 32, 64, 128]

#     @torch.no_grad()
#     def _momentum_update_teacher(self):
#         """Teacher 모델을 EMA로 서서히 업데이트"""
#         for param_q, param_k in zip(self.backbone.parameters(), self.teacher.backbone.parameters()):
#             param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)
#         if self.with_neck:
#             for param_q, param_k in zip(self.neck.parameters(), self.teacher.neck.parameters()):
#                 param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)

#     def forward_train(self,
#                       img,
#                       img_metas,
#                       gt_bboxes,
#                       gt_labels,
#                       gt_bboxes_3d,
#                       gt_labels_3d,
#                       centers2d,  # [중요] FCOS3D의 핵심 입력
#                       depths,
#                       attr_labels=None,
#                       **kwargs):
        
#         # Teacher Update
#         if self.use_distill:
#             self._momentum_update_teacher()

#         # Camera Parameter 추출 (Batch Stack) -> Cyclic 모듈에 전달용
#         # img_metas[i]['cam2img']는 list 형태일 수 있으므로 Tensor로 변환
#         cam2imgs = torch.stack([torch.as_tensor(m['cam2img']) for m in img_metas]).to(img.device)

#         # 1. Feature Extraction
#         x = self.extract_feat(img)
        
#         teacher_x = None
#         if self.use_distill:
#             with torch.no_grad():
#                 teacher_x = self.teacher.extract_feat(img)

#         losses = {}
#         new_student_feats = []
        
#         total_cyclic_loss = 0
#         total_distill_loss = 0

#         # Multi-scale Loop (P3 ~ P7)
#         for i, feat in enumerate(x):
#             current_stride = self.fpn_strides[i]
            
#             # ---------------------------------------------------
#             # A. Cyclic Disentanglement
#             # ---------------------------------------------------
#             if self.use_cyclic:
#                 # cam2img와 centers2d를 모두 전달하여 Geometry-Aware Feature 생성
#                 content_feat, style_feat, cyc_loss_dict = self.cyclic_module(
#                     feat, 
#                     gt_bboxes, 
#                     centers2d, 
#                     stride=current_stride,
#                     cam2img=cam2imgs 
#                 )
                
#                 new_student_feats.append(content_feat)
#                 total_cyclic_loss += cyc_loss_dict['loss_total']
#             else:
#                 new_student_feats.append(feat)

#             # ---------------------------------------------------
#             # B. Self-Distillation
#             # ---------------------------------------------------
#             if self.use_distill:
#                 student_feat_final = new_student_feats[-1]
#                 teacher_feat_final = teacher_x[i]
                
#                 dist_loss = self.distill_module(
#                     student_feat=student_feat_final,
#                     teacher_feat=teacher_feat_final,
#                     gt_bboxes=gt_bboxes,
#                     centers2d=centers2d, # Center Sampling을 위해 필수
#                     stride=current_stride
#                 )
#                 total_distill_loss += dist_loss

#         # Feature 교체 (Head에는 정제된 Feature가 들어감)
#         x = tuple(new_student_feats)
        
#         # Loss 등록
#         if self.use_cyclic:
#             losses['loss_cyclic'] = total_cyclic_loss * self.cyclic_weight
#         if self.use_distill:
#             losses['loss_distill'] = total_distill_loss * self.distill_weight

#         # 3. Head Forward
#         # FCOSMono3DHead의 forward_train 호출
#         head_losses = self.bbox_head.forward_train(x, img_metas, gt_bboxes,
#                                               gt_labels, gt_bboxes_3d,
#                                               gt_labels_3d, centers2d,
#                                               depths, attr_labels, **kwargs)
        
#         losses.update(head_losses)
#         return losses


# import torch
# import copy
# from mmdet.models import DETECTORS
# from mmdet3d.models.detectors.fcos_mono3d import FCOSMono3D

# # 두 가지 버전의 모듈을 모두 Import
# from mmdet3d.models.utils import (
#     CyclicDisentangleModule,       # 오리지널
#     SelfDistillModule,             # 오리지널
#     CameraCyclicDisentangleModule, # 카메라 버전 (이름 변경 가정)
#     CameraSelfDistillModule        # 카메라 버전 (이름 변경 가정)
# )

# @DETECTORS.register_module()
# class MonoSDG(FCOSMono3D):
#     def __init__(self,
#                  backbone,
#                  neck,
#                  bbox_head,
#                  train_cfg=None,
#                  test_cfg=None,
#                  pretrained=None,
#                  use_cyclic=True,
#                  use_distill=True,
#                  use_camera_condition=False,  # [스위치] 이거 하나로 모드 변경
#                  cyclic_loss_weight=0.1,
#                  distill_loss_weight=0.05,
#                  **kwargs):
        
#         # Head Type 강제 변경 (Depth Normalization용)
#         if bbox_head['type'] == 'FCOSMono3DHead':
#             bbox_head['type'] = 'MonoSDGHead'
            
#         super(MonoSDG, self).__init__(
#             backbone, neck, bbox_head, train_cfg, test_cfg, pretrained, **kwargs)
        
#         self.use_cyclic = use_cyclic
#         self.use_distill = use_distill
#         self.use_camera_condition = use_camera_condition # 상태 저장
        
#         self.cyclic_weight = cyclic_loss_weight
#         self.distill_weight = distill_loss_weight

#         # -----------------------------------------------------------
#         # [통합 로직 1] 모듈 선택 (Factory Pattern)
#         # -----------------------------------------------------------
#         if self.use_cyclic:
#             if self.use_camera_condition:
#                 self.cyclic_module = CameraCyclicDisentangleModule(in_channels=256)
#             else:
#                 self.cyclic_module = CyclicDisentangleModule(in_channels=256)
            
#         if self.use_distill:
#             if self.use_camera_condition:
#                 self.distill_module = CameraSelfDistillModule()
#             else:
#                 self.distill_module = SelfDistillModule()
            
#             # Teacher Init
#             self.teacher = copy.deepcopy(self)
#             for param in self.teacher.parameters():
#                 param.requires_grad = False
#             self.teacher.eval()
#             self.momentum = 0.999

#         self.fpn_strides = [8, 16, 32, 64, 128]

#     @torch.no_grad()
#     def _momentum_update_teacher(self):
#         for param_q, param_k in zip(self.backbone.parameters(), self.teacher.backbone.parameters()):
#             param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)
#         if self.with_neck:
#             for param_q, param_k in zip(self.neck.parameters(), self.teacher.neck.parameters()):
#                 param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)

#     def forward_train(self, img, img_metas, gt_bboxes, gt_labels, gt_bboxes_3d,
#                       gt_labels_3d, centers2d, depths, attr_labels=None, **kwargs):
        
#         if self.use_distill:
#             self._momentum_update_teacher()

#         # Camera Parameter 준비 (Camera Condition일 때만 쓰임)
#         cam2imgs = None
#         if self.use_camera_condition:
#             cam2imgs = torch.stack([torch.as_tensor(m['cam2img']) for m in img_metas]).to(img.device)

#         x = self.extract_feat(img)
        
#         teacher_x = None
#         if self.use_distill:
#             with torch.no_grad():
#                 teacher_x = self.teacher.extract_feat(img)

#         losses = {}
#         new_student_feats = []
#         total_cyclic_loss = 0
#         total_distill_loss = 0

#         for i, feat in enumerate(x):
#             current_stride = self.fpn_strides[i]
            
#             # -----------------------------------------------------------
#             # [통합 로직 2] 인자 전달 분기 (Argument Dispatch)
#             # -----------------------------------------------------------
            
#             # A. Cyclic
#             if self.use_cyclic:
#                 if self.use_camera_condition:
#                     # 카메라 버전은 cam2img가 필수
#                     content_feat, style_feat, cyc_loss_dict = self.cyclic_module(
#                         feat, gt_bboxes, centers2d, stride=current_stride, 
#                         cam2img=cam2imgs 
#                     )
#                 else:
#                     # 오리지널 버전은 cam2img 안 받음
#                     content_feat, style_feat, cyc_loss_dict = self.cyclic_module(
#                         feat, gt_bboxes, centers2d, stride=current_stride
#                     )
                
#                 new_student_feats.append(content_feat)
#                 total_cyclic_loss += cyc_loss_dict['loss_total']
#             else:
#                 new_student_feats.append(feat)

#             # B. Distill
#             if self.use_distill:
#                 student_feat_final = new_student_feats[-1]
#                 teacher_feat_final = teacher_x[i]
                
#                 if self.use_camera_condition:
#                     dist_loss = self.distill_module(
#                         student_feat=student_feat_final,
#                         teacher_feat=teacher_feat_final,
#                         gt_bboxes=gt_bboxes,
#                         centers2d=centers2d, 
#                         stride=current_stride,
#                         cam2img=cam2imgs
#                     )
#                 else:
#                     dist_loss = self.distill_module(
#                         student_feat=student_feat_final,
#                         teacher_feat=teacher_feat_final,
#                         gt_bboxes=gt_bboxes,
#                         centers2d=centers2d, 
#                         stride=current_stride
#                     )
#                 total_distill_loss += dist_loss

#         x = tuple(new_student_feats)
        
#         if self.use_cyclic:
#             losses['loss_cyclic'] = total_cyclic_loss * self.cyclic_weight
#         if self.use_distill:
#             losses['loss_distill'] = total_distill_loss * self.distill_weight

#         # Head Forward
#         head_losses = self.bbox_head.forward_train(x, img_metas, gt_bboxes,
#                                               gt_labels, gt_bboxes_3d,
#                                               gt_labels_3d, centers2d,
#                                               depths, attr_labels, **kwargs)
        
#         losses.update(head_losses)
#         return losses


import torch
import copy
from typing import Dict, List
from torch import Tensor

from mmdet3d.registry import MODELS
from mmdet3d.structures import Det3DDataSample
from .fcos_mono3d import FCOSMono3D

# 두 가지 버전의 모듈 모두 Import
from mmdet3d.models.utils import (
    CyclicDisentangleModule,       
    SelfDistillModule,             
    CameraCyclicDisentangleModule, 
    CameraSelfDistillModule        
)

@MODELS.register_module()
class MonoSDG(FCOSMono3D):
    def __init__(self,
                 backbone,
                 neck,
                 bbox_head,
                 train_cfg=None,
                 test_cfg=None,
                 data_preprocessor=None,
                 init_cfg=None,
                 # Custom Arguments
                 use_cyclic=True,
                 use_distill=True,
                 use_camera_condition=False, # [스위치]
                 cyclic_loss_weight=0.1,
                 distill_loss_weight=0.05,
                 **kwargs):
        
        # -----------------------------------------------------------
        # [핵심 수정] use_camera_condition이 True일 때만 Head 교체
        # -----------------------------------------------------------
        self.use_camera_condition = use_camera_condition
        
        if self.use_camera_condition:
            # 1. Head Type 변경 (FCOSMono3DHead -> MonoSDGHead)
            # Normalized Depth (Z/f) 학습을 위함
            if bbox_head['type'] == 'FCOSMono3DHead':
                bbox_head['type'] = 'MonoSDGHead'
                
            # 2. BBox Coder 변경 (FCOS3DBBoxCoder -> MonoSDGBBoxCoder)
            # Inference 시 Z = (Z/f) * f 로 복원하기 위함
            if bbox_head.get('bbox_coder', {}).get('type') == 'FCOS3DBBoxCoder':
                bbox_head['bbox_coder']['type'] = 'MonoSDGBBoxCoder'
        
        # 부모 클래스 초기화 (수정된 bbox_head가 전달됨)
        super().__init__(
            backbone=backbone,
            neck=neck,
            bbox_head=bbox_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg,
            **kwargs)
        
        self.use_cyclic = use_cyclic
        self.use_distill = use_distill
        self.cyclic_weight = cyclic_loss_weight
        self.distill_weight = distill_loss_weight
        if 'strides' in bbox_head:
            self.fpn_strides = bbox_head['strides']  # 예: [8, 16, 32, 64, 128]
        else:
            # fallback (config가 없는 경우)
            self.fpn_strides = [8, 16, 32, 64, 128]
        # -----------------------------------------------------------
        # 모듈 선택 로직 (Original vs Camera-Aware)
        # -----------------------------------------------------------
        
        # 1. Cyclic Module
        if self.use_cyclic:
            if self.use_camera_condition:
                self.cyclic_module = CameraCyclicDisentangleModule(in_channels=256)
            else:
                self.cyclic_module = CyclicDisentangleModule(in_channels=256, regress_ranges=self.bbox_head.regress_ranges)
            
        # 2. Self-Distill Module
        if self.use_distill:
            if self.use_camera_condition:
                self.distill_module = CameraSelfDistillModule(
                    in_channels=256,
                    num_levels=len(self.fpn_strides), # 5개
                    global_weight=1.0, # 필요시 조정
                    local_weight=1.0   # 필요시 조정
                )
            else:
                self.distill_module = SelfDistillModule(
                    in_channels=256,
                    num_levels=len(self.fpn_strides), # 5개
                    global_weight=1.0, # 필요시 조정
                    local_weight=1.0   # 필요시 조정
                )


    def loss(self, batch_inputs_dict: Dict[str, Tensor],
                batch_data_samples: List[Det3DDataSample],
                **kwargs) -> Dict[str, Tensor]:

            # print('monosdg detector')
            # 2. 데이터 추출
            imgs = batch_inputs_dict['imgs']
            
            gt_bboxes_list = []
            centers2d_list = []
            cam2imgs_list = []

            for data_sample in batch_data_samples:
                gt_bboxes_list.append(data_sample.gt_instances.bboxes)
                centers2d_list.append(data_sample.gt_instances_3d.centers_2d)
                cam2imgs_list.append(torch.tensor(data_sample.metainfo['cam2img']))

            # Camera Parameter 준비
            cam2imgs = None
            if self.use_camera_condition:
                cam2imgs = torch.stack(cam2imgs_list).to(imgs.device)

            # 3. Student Feature Extraction (Encoder Output)
            # x: [P3_feat, P4_feat, P5_feat, P6_feat, P7_feat] (Raw Features)
            # print(imgs.shape) #[1, 3, 928, 1600]
            x = self.extract_feat(batch_inputs_dict)
            # multi scale 0 level shape : torch.Size([1, 256, 116, 200]) P3
            # multi scale 1 level shape : torch.Size([1, 256, 58, 100])  P4
            # multi scale 2 level shape : torch.Size([1, 256, 29, 50])   P5
            # multi scale 3 level shape : torch.Size([1, 256, 15, 25])   P6
            # multi scale 4 level shape : torch.Size([1, 256, 8, 13])    P7

            losses = {}
            new_student_feats = []
            total_cyclic_loss = 0
            total_distill_loss = 0

            # 5. Multi-scale Loop (P3 ~ P7)
            for i, feat in enumerate(x):
                # print(f'multi scale {i} level shape : {feat.shape}')
                current_stride = self.fpn_strides[i]
                # print(f'current_stride : {current_stride}')
                
                # --- A. Cyclic Disentanglement ---
                if self.use_cyclic:
                    if self.use_camera_condition:
                        recon_feat, F_di, cyc_loss_dict = self.cyclic_module(
                            feat, gt_bboxes_list, centers2d_list, stride=current_stride, cam2img=cam2imgs
                        )
                    else:
                        recon_feat, F_di, cyc_loss_dict = self.cyclic_module(
                            feat, gt_bboxes_list, centers2d_list, stride=current_stride
                        )
                    
                    total_cyclic_loss += cyc_loss_dict['loss_total']

                    # --- B. Self-Distillation ---
                    if self.use_distill:
                        # -------------------------------------------------------
                        # [수정] Teacher & Student 재정의 (In-Scale Self-Distillation)
                        # -------------------------------------------------------
                        
                        # 1. Teacher = Content Feature (정제된 특징)
                        # 중요: Teacher로는 Gradient가 흐르면 안 되므로 .detach() 필수
                        teacher_feature = F_di.detach()
                        
                        # 2. Student = Raw Feature (Encoder에서 막 나온 특징, 즉 feat)
                        # "Raw Feature야, 너도 Content Feature처럼 깨끗해져라"
                        student_feature = feat 

                        # 3. Distillation Module 호출 (Global + Local)
                        # 위에서 정의한 SelfDistillModule 클래스 사용
                        dist_loss = self.distill_module(
                            student_feat=student_feature,  # Raw
                            teacher_feat=teacher_feature,  # Content
                            level_idx=i,                   # Adapter 선택용 Index
                            gt_bboxes=gt_bboxes_list,
                            centers2d=centers2d_list, # Local Loss용
                            stride=current_stride          # Local Loss용
                        )
                        
                        total_distill_loss += dist_loss

                    
                    new_student_feats.append(recon_feat)

                else:
                    # Cyclic 미사용 시 그대로 통과
                    new_student_feats.append(feat)

            # Feature 교체 (Head에는 정제된 Feature들이 들어감)
            x = tuple(new_student_feats)
            
            # Loss 등록
            if self.use_cyclic:
                losses['loss_cyclic'] = total_cyclic_loss * self.cyclic_weight
            if self.use_distill:
                losses['loss_distill'] = total_distill_loss * self.distill_weight

            # 6. Head Loss 계산
            head_losses = self.bbox_head.loss(x, batch_data_samples)
            
            losses.update(head_losses)
            return losses