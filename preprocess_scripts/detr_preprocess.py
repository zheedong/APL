"""
DETR 모델을 사용하여 비디오 프레임에서 feature와 bbox를 추출하는 스크립트
transformers 4.30.2 기준
"""
import torch
import numpy as np
from transformers import DetrImageProcessor, DetrForObjectDetection
from PIL import Image
import cv2
import os
from pathlib import Path
from tqdm import tqdm
import argparse


class DETRFeatureExtractor:
    def __init__(self, model_name='facebook/detr-resnet-50', device='cuda'):
        """
        DETR feature extractor 초기화
        
        Args:
            model_name: Hugging Face 모델 이름
            device: 사용할 디바이스 ('cuda' or 'cpu')
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # DETR processor와 model 로드 (transformers 4.30.2)
        self.processor = DetrImageProcessor.from_pretrained(model_name)
        self.model = DetrForObjectDetection.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        
        print(f"DETR model loaded: {model_name}")
    
    def extract_features_from_image(self, image):
        """
        단일 이미지에서 feature와 bbox를 추출
        
        Args:
            image: PIL Image 또는 numpy array
            
        Returns:
            features: 추출된 feature (num_queries, hidden_dim)
            bboxes: 추출된 bbox 좌표 (num_queries, 4) [x_center, y_center, width, height]
        """
        # PIL Image로 변환
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        # 이미지 전처리
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # DETR 모델로 추론
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        # Feature 추출 (last_hidden_state에서 object queries 사용)
        # outputs.last_hidden_state shape: (batch_size, num_queries, hidden_dim)
        features = outputs.last_hidden_state[0].cpu().numpy()  # (num_queries, hidden_dim)
        
        # Bbox 추출 (transformers 4.30.2에서는 pred_boxes 사용)
        # pred_boxes shape: (batch_size, num_queries, 4)
        # bbox format: [x_center, y_center, width, height] (normalized, 0-1 범위)
        bboxes = outputs.pred_boxes[0]
        W, H = image.size  # PIL: (width, height)

        cx, cy, w, h = bboxes.unbind(-1)

        x1 = (cx - 0.5 * w) * W
        y1 = (cy - 0.5 * h) * H
        x2 = (cx + 0.5 * w) * W
        y2 = (cy + 0.5 * h) * H

        # optional: clamp to image bounds
        x1 = x1.clamp(0, W)
        x2 = x2.clamp(0, W)
        y1 = y1.clamp(0, H)
        y2 = y2.clamp(0, H)

        # append W,H per query
        wh = torch.tensor([W, H], device=bboxes.device, dtype=bboxes.dtype).view(1, 2).repeat(bboxes.size(0), 1)
        bboxes_xyxy_wh = torch.stack([x1, y1, x2, y2], dim=-1)
        bboxes_xyxy_wh = torch.cat([bboxes_xyxy_wh, wh], dim=-1)  # (num_queries, 6)

        # numpy로 저장
        bboxes = bboxes_xyxy_wh.cpu().numpy().astype(np.float32)

        return features, bboxes
    
    def extract_from_video(self, video_path, num_frames=10):
        """
        비디오에서 프레임을 추출하고 feature와 bbox를 계산
        
        Args:
            video_path: 비디오 파일 경로 (str 또는 Path)
            num_frames: 추출할 프레임 개수 (기본값: 10)
            
        Returns:
            all_features: 모든 프레임의 feature 배열 (num_frames, num_queries, hidden_dim)
            all_bboxes: 모든 프레임의 bbox 배열 (num_frames, num_queries, 4)
        """
        # Path 객체를 문자열로 변환 (OpenCV는 문자열 경로를 요구함)
        if isinstance(video_path, Path):
            video_path_str = str(video_path)
        else:
            video_path_str = video_path
        
        cap = cv2.VideoCapture(video_path_str)
        if not cap.isOpened():
            raise ValueError(f"비디오를 열 수 없습니다: {video_path}")
        
        # 비디오의 총 프레임 수 확인
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames == 0:
            cap.release()
            raise ValueError(f"비디오에서 프레임을 읽을 수 없습니다: {video_path}")
        
        # 추출할 프레임 인덱스 계산 (균등하게 분산)
        if total_frames < num_frames:
            # 예: [0,1,2] -> [0,1,2,2,2,2,2,2,2,2] (마지막 프레임 반복)
            frame_indices = list(range(total_frames))
            frame_indices += [total_frames - 1] * (num_frames - total_frames)
        elif total_frames == num_frames:
            frame_indices = list(range(total_frames))
        else:
            frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int).tolist()
        
        all_features = []
        all_bboxes = []
        frame_count = 0
        target_idx = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 현재 프레임이 추출 대상인지 확인
            if target_idx < len(frame_indices) and frame_count == frame_indices[target_idx]:
                # BGR to RGB 변환
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_pil = Image.fromarray(frame_rgb)
                
                # Feature와 bbox 추출
                features, bboxes = self.extract_features_from_image(frame_pil)
                all_features.append(features)
                all_bboxes.append(bboxes)
                target_idx += 1
            
            # 필요한 프레임을 모두 추출했으면 종료
            if target_idx >= len(frame_indices):
                break
            
            frame_count += 1
        
        cap.release()
        
        # numpy array로 변환
        if len(all_features) > 0:
            all_features = np.array(all_features)  # (num_frames, num_queries, hidden_dim)
            all_bboxes = np.array(all_bboxes)  # (num_frames, num_queries, 4)
        else:
            raise ValueError(f"비디오에서 프레임을 추출할 수 없습니다: {video_path}")
        
        return all_features, all_bboxes
    
    def extract_from_frames_dir(self, frames_dir, frame_pattern='*.jpg'):
        """
        프레임 디렉토리에서 feature와 bbox를 추출
        
        Args:
            frames_dir: 프레임 이미지들이 있는 디렉토리
            frame_pattern: 프레임 파일 패턴 (예: '*.jpg', 'frame_*.png')
            
        Returns:
            all_features: 모든 프레임의 feature 배열 (num_frames, num_queries, hidden_dim)
            all_bboxes: 모든 프레임의 bbox 배열 (num_frames, num_queries, 4)
        """
        frames_path = Path(frames_dir)
        frame_files = sorted(frames_path.glob(frame_pattern))
        
        if len(frame_files) == 0:
            raise ValueError(f"프레임을 찾을 수 없습니다: {frames_dir}/{frame_pattern}")
        
        all_features = []
        all_bboxes = []
        
        for frame_file in tqdm(frame_files, desc="Processing frames"):
            try:
                image = Image.open(frame_file).convert('RGB')
                features, bboxes = self.extract_features_from_image(image)
                all_features.append(features)
                all_bboxes.append(bboxes)
            except Exception as e:
                print(f"프레임 처리 에러 ({frame_file.name}): {e}")
                continue
        
        # numpy array로 변환
        if len(all_features) > 0:
            all_features = np.array(all_features)  # (num_frames, num_queries, hidden_dim)
            all_bboxes = np.array(all_bboxes)  # (num_frames, num_queries, 4)
        else:
            raise ValueError(f"프레임을 처리할 수 없습니다: {frames_dir}")
        
        return all_features, all_bboxes


def process_video_dataset(video_dir, output_dir, extractor, video_ext='.mp4', num_frames=10):
    """
    비디오 데이터셋 전체를 처리
    
    Args:
        video_dir: 비디오 파일들이 있는 디렉토리
        output_dir: 결과를 저장할 디렉토리
        extractor: DETRFeatureExtractor 인스턴스
        video_ext: 비디오 파일 확장자
        num_frames: 각 비디오에서 추출할 프레임 개수 (기본값: 10)
    """
    video_dir = Path(video_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    video_files = list(video_dir.glob(f"*{video_ext}"))
    
    if len(video_files) == 0:
        print(f"비디오 파일을 찾을 수 없습니다: {video_dir}/*{video_ext}")
        return
    
    print(f"총 {len(video_files)}개의 비디오를 처리합니다.")
    
    for video_file in tqdm(video_files, desc="Processing videos"):
        try:
            # 비디오에서 feature와 bbox 추출
            features, bboxes = extractor.extract_from_video(video_file, num_frames=num_frames)
            
            # npz 파일로 저장 (dataloader 형식에 맞춤)
            output_file = output_dir / f"{video_file.stem}.npz"
            np.savez(output_file, feature=features, bbox=bboxes)
            
        except Exception as e:
            print(f"에러 발생 ({video_file.name}): {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"처리 완료! 결과는 {output_dir}에 저장되었습니다.")


def process_frames_dataset(frames_base_dir, output_dir, extractor):
    """
    프레임 디렉토리 데이터셋 전체를 처리
    
    Args:
        frames_base_dir: 각 비디오별 프레임 디렉토리가 있는 기본 디렉토리
        output_dir: 결과를 저장할 디렉토리
        extractor: DETRFeatureExtractor 인스턴스
    """
    frames_base_dir = Path(frames_base_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    frame_dirs = [d for d in frames_base_dir.iterdir() if d.is_dir()]
    
    if len(frame_dirs) == 0:
        print(f"프레임 디렉토리를 찾을 수 없습니다: {frames_base_dir}")
        return
    
    print(f"총 {len(frame_dirs)}개의 비디오 프레임 디렉토리를 처리합니다.")
    
    for frame_dir in tqdm(frame_dirs, desc="Processing frame directories"):
        try:
            # 프레임 디렉토리에서 feature와 bbox 추출
            features, bboxes = extractor.extract_from_frames_dir(frame_dir)
            
            # npz 파일로 저장
            output_file = output_dir / f"{frame_dir.name}.npz"
            np.savez(output_file, feature=features, bbox=bboxes)
            
        except Exception as e:
            print(f"에러 발생 ({frame_dir.name}): {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"처리 완료! 결과는 {output_dir}에 저장되었습니다.")


def main():
    parser = argparse.ArgumentParser(description='DETR를 사용하여 feature와 bbox 추출')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='입력 비디오 또는 프레임 디렉토리')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='결과를 저장할 디렉토리')
    parser.add_argument('--model_name', type=str, default='facebook/detr-resnet-50',
                        help='Hugging Face DETR 모델 이름')
    parser.add_argument('--device', type=str, default='cuda',
                        help='사용할 디바이스 (cuda 또는 cpu)')
    parser.add_argument('--mode', type=str, default='video', choices=['video', 'frames'],
                        help='입력 모드: video (비디오 파일) 또는 frames (프레임 디렉토리)')
    parser.add_argument('--video_ext', type=str, default='.mp4',
                        help='비디오 파일 확장자 (mode=video일 때)')
    parser.add_argument('--frame_pattern', type=str, default='*.jpg',
                        help='프레임 파일 패턴 (mode=frames일 때)')
    parser.add_argument('--num_frames', type=int, default=10,
                        help='각 비디오에서 추출할 프레임 개수 (mode=video일 때, 기본값: 10)')
    
    args = parser.parse_args()
    
    # DETR extractor 초기화
    extractor = DETRFeatureExtractor(model_name=args.model_name, device=args.device)
    
    # 모드에 따라 처리
    if args.mode == 'video':
        process_video_dataset(
            video_dir=args.input_dir,
            output_dir=args.output_dir,
            extractor=extractor,
            video_ext=args.video_ext,
            num_frames=args.num_frames
        )
    else:  # frames
        process_frames_dataset(
            frames_base_dir=args.input_dir,
            output_dir=args.output_dir,
            extractor=extractor
        )


if __name__ == '__main__':
    main()
