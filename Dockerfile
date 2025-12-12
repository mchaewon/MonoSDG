# ---------------------------------------------------------
# Base Image: CUDA 11.8 + cuDNN8 + Ubuntu 20.04
# ---------------------------------------------------------
FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu20.04

ENV DEBIAN_FRONTEND=noninteractive

# ---------------------------------------------------------
# 기본 리눅스 패키지 설치
# ---------------------------------------------------------
RUN apt-get update && apt-get install -y \
    git wget curl vim ca-certificates \
    python3 python3-pip python3-dev python3-setuptools \
    build-essential cmake libglib2.0-0 libgl1-mesa-glx \
    libjpeg-dev libpng-dev libeigen3-dev libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python python /usr/bin/python3 1
RUN pip3 install --upgrade pip

# ---------------------------------------------------------
# PyTorch 2.0.1 + CUDA 11.8
# ---------------------------------------------------------
RUN pip install torch==2.0.1+cu118 \
                 torchvision==0.15.2+cu118 \
                 torchaudio==2.0.2+cu118 \
    --extra-index-url https://download.pytorch.org/whl/cu118

# ---------------------------------------------------------
# OpenMIM + MMEngine + MMCV-Full + MMDetection 설치
# ---------------------------------------------------------

# OpenMIM
RUN pip install -U openmim

# MMEngine
RUN mim install mmengine

# mmcv-full for torch2.0.1 + CUDA11.8
RUN pip install "mmcv>=2.0.0rc4, <2.2.0" -f \
    https://download.openmmlab.com/mmcv/dist/cu118/torch2.0.1/index.html

# MMDetection (3.0 ≤ version < 3.3)
RUN mim install "mmdet>=3.0.0,<3.3.0"

# ---------------------------------------------------------
# Single-DGOD 관련 패키지 + 일반적 필수 패키지
# ---------------------------------------------------------
RUN pip install \
    cython \
    cffi \
    opencv-python \
    scipy \
    msgpack \
    easydict \
    matplotlib \
    pyyaml \
    tensorboardX \
    tqdm \
    numpy \
    pycocotools \
    shapely \
    pillow \
    ipython \
    tabulate \
    rich \
    pyyaml

# ---------------------------------------------------------
# 작업 디렉토리 설정
# ---------------------------------------------------------
WORKDIR /home/mmdetection3d

# ---------------------------------------------------------
# 이후 mmdetection3d(로컬 코드)를 컨테이너에 복사해서 설치
# (docker build 시 mmdetection3d 폴더가 동일 경로에 있어야 함)
# ---------------------------------------------------------
COPY . /home/mmdetection3d

# mmdet3d 로컬 설치
RUN pip install --no-build-isolation .

# ---------------------------------------------------------
# PATH 정리
# ---------------------------------------------------------
ENV PYTHONPATH=/home/mmdetection3d:$PYTHONPATH

CMD ["/bin/bash"]
