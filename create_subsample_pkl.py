import pickle
import random
import argparse
import os
import copy

def main(args):
    input_path = args.input
    output_path = args.out
    ratio = args.ratio

    print(f"🚀 [Start] Loading original pickle file: {input_path}")
    
    if not os.path.exists(input_path):
        print(f"❌ Error: File not found at {input_path}")
        return

    # 1. Load Data
    with open(input_path, "rb") as f:
        data = pickle.load(f)

    # 2. Check Data Structure (mmdet3d versions compatibility)
    # mmdet3d v1.x: dict with 'infos' (or 'data_list') and 'metadata'
    # mmdet3d v0.x: list of dicts
    
    is_dict_wrapper = isinstance(data, dict)
    
    if is_dict_wrapper:
        # 키값 찾기 (보통 'infos' 아니면 'data_list' 입니다)
        if 'infos' in data:
            key_name = 'infos'
        elif 'data_list' in data:
            key_name = 'data_list'
        else:
            print("❌ Error: Dictionary found but no 'infos' or 'data_list' key.")
            print(f"   Available keys: {data.keys()}")
            return
        
        full_infos = data[key_name]
        print(f"✅ Detected dictionary structure. Key used: '{key_name}'")
        if 'metadata' in data:
            print(f"   Metadata version: {data['metadata'].get('version', 'unknown')}")
    else:
        # 리스트 자체가 데이터인 구버전
        full_infos = data
        key_name = None
        print("✅ Detected raw list structure (Legacy format).")

    total_len = len(full_infos)
    target_len = int(total_len * ratio)
    
    print(f"📊 Total frames: {total_len}")
    print(f"✂️  Sampling ratio: {ratio} (Target: {target_len} frames)")

    # 3. Random Sampling
    random.seed(0)  # 재현성을 위한 시드 고정
    
    # 순서를 유지하고 싶다면 random.sample 후 sort를 해야 하지만, 
    # 학습용 데이터는 셔플되어도 상관없으므로 바로 sample 합니다.
    sampled_infos = random.sample(full_infos, target_len)

    # 4. Reconstruct Data
    if is_dict_wrapper:
        # 원본 데이터(메타데이터 포함)를 복사한 후 infos만 교체
        new_data = copy.deepcopy(data)
        new_data[key_name] = sampled_infos
    else:
        new_data = sampled_infos

    # 5. Save Data
    print(f"💾 Saving to: {output_path}")
    with open(output_path, "wb") as f:
        pickle.dump(new_data, f)

    print(f"\n🎉 Done! Created {output_path} with {len(sampled_infos)} frames.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create subsampled nuScenes pickle file.")
    
    parser.add_argument("--input", type=str, default= 'data/nuscenes/nuscenes_infos_train.pkl', 
                        help="Path to the original .pkl file (e.g., nuscenes_infos_train.pkl)")
    parser.add_argument("--out", type=str, default="data/nuscenes/nuscenes_infos_train_subsample.pkl", 
                        help="Path to save the new .pkl file")
    parser.add_argument("--ratio", type=float, default=0.25, 
                        help="Subsampling ratio (e.g., 0.25 for 1/4)")
    
    args = parser.parse_args()
    main(args)

# import pickle
# import pprint  # 데이터를 예쁘게 출력해주는 라이브러리
# import os

# # ==========================================
# # ▼ 확인하고 싶은 파일 경로를 여기에 입력하세요
# file_path = "data/nuscenes/nuscenes_infos_train.pkl"
# # ==========================================

# def inspect_pkl(path):
#     if not os.path.exists(path):
#         print(f"❌ 파일을 찾을 수 없습니다: {path}")
#         return

#     print(f"🚀 Loading... {path}")
    
#     with open(path, "rb") as f:
#         data = pickle.load(f)

#     # 데이터 타입 확인
#     print(f"✅ Data Type: {type(data)}")

#     # 실제 아이템 리스트 추출 로직
#     items_list = []
    
#     if isinstance(data, dict):
#         print(f"🔑 Keys in Dict: {list(data.keys())}")
        
#         # mmdetection3d 버전에 따라 키값이 다를 수 있음
#         if 'infos' in data:
#             items_list = data['infos']
#             print("👉 Found data in key: 'infos'")
#         elif 'data_list' in data:
#             items_list = data['data_list']
#             print("👉 Found data in key: 'data_list'")
#         else:
#             print("⚠️ 'infos'나 'data_list' 키를 찾을 수 없습니다. 내용을 직접 확인하세요.")
#             return
            
#     elif isinstance(data, list):
#         items_list = data
#         print("👉 Data is a raw list.")

#     # 첫 번째 아이템 출력
#     if len(items_list) > 0:
#         first_item = items_list[0]
#         print(f"\n📊 Total Items: {len(items_list)}")
#         print("\n=== 🔍 [첫 번째 아이템(Frame) 구조 확인] ===")
        
#         # depth=2 정도로 제한해서 너무 길지하게 않게 볼 수도 있고, 
#         # 전체를 보고 싶으면 depth 파라미터를 지우세요.
#         pprint.pprint(first_item, indent=1, width=100) 
        
#         print("\n===========================================")
        
#         # 카메라 정보만 따로 확인 (검증용)
#         if 'cams' in first_item:
#             print("\n📸 [Camera Keys Check]")
#             print(list(first_item['cams'].keys()))
#             print("--> 6개 뷰(FRONT, BACK, LEFT, RIGHT 등)가 모두 보여야 정상입니다.")
            
#     else:
#         print("❌ 리스트가 비어있습니다.")

# if __name__ == "__main__":
#     inspect_pkl(file_path)