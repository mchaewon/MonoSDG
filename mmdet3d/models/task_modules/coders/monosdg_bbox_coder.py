import torch
from mmdet3d.registry import TASK_UTILS
from .fcos3d_bbox_coder import FCOS3DBBoxCoder

@TASK_UTILS.register_module()
class MonoSDGBBoxCoder(FCOS3DBBoxCoder):
    """
    Normalized Depth (Z/f)를 학습한 모델의 출력을
    실제 Absolute Depth (Z)로 변환해주는 Coder
    """
    def decode(self, bbox, scale, stride, training, cls_score=None, cam2img=None):
        # 1. 기존 FCOS3D Decode 수행 (여기서 Depth는 Z/f 상태로 복원됨)
        bbox = super().decode(bbox, scale, stride, training, cls_score)
        
        # 2. Depth Renormalization (Z_abs = Z_norm * f)
        if cam2img is not None:
            # cam2img는 (4, 4) 텐서 (단일 이미지 처리 중)
            focal_length = cam2img[0, 0]
            
            # bbox[:, 2]가 Depth 값임
            bbox[:, 2] = bbox[:, 2] * focal_length
            
        return bbox