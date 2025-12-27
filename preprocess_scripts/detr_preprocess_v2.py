"""
DETR 모델을 사용하여 비디오 프레임에서 feature와 bbox를 추출하는 스크립트 (v2)
DETRdemo 직접 구현 버전
"""
from PIL import Image
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
import argparse

import torch
from torch import nn
from torchvision.models import resnet50
import torchvision.transforms as T
torch.set_grad_enabled(False)

# DETR
class DETRdemo(nn.Module):
    """
    Demo DETR implementation.

    Demo implementation of DETR in minimal number of lines, with the
    following differences wrt DETR in the paper:
    * learned positional encoding (instead of sine)
    * positional encoding is passed at input (instead of attention)
    * fc bbox predictor (instead of MLP)
    The model achieves ~40 AP on COCO val5k and runs at ~28 FPS on Tesla V100.
    Only batch size 1 supported.
    """
    def __init__(self, num_classes, hidden_dim=256, nheads=8,
                 num_encoder_layers=6, num_decoder_layers=6):
        super().__init__()

        # create ResNet-50 backbone
        self.backbone = resnet50()
        del self.backbone.fc

        # create conversion layer
        self.conv = nn.Conv2d(2048, hidden_dim, 1)

        # create a default PyTorch transformer
        self.transformer = nn.Transformer(
            hidden_dim, nheads, num_encoder_layers, num_decoder_layers)

        # prediction heads, one extra class for predicting non-empty slots
        # note that in baseline DETR linear_bbox layer is 3-layer MLP
        self.linear_class = nn.Linear(hidden_dim, num_classes + 1)
        self.linear_bbox = nn.Linear(hidden_dim, 4)

        # output positional encodings (object queries)
        self.query_pos = nn.Parameter(torch.rand(100, hidden_dim))

        # spatial positional encodings
        # note that in baseline DETR we use sine positional encodings
        self.row_embed = nn.Parameter(torch.rand(50, hidden_dim // 2))
        self.col_embed = nn.Parameter(torch.rand(50, hidden_dim // 2))

    def forward(self, inputs, return_features=False):
        # propagate inputs through ResNet-50 up to avg-pool layer
        x = self.backbone.conv1(inputs)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        # convert from 2048 to 256 feature planes for the transformer
        h = self.conv(x)

        # construct positional encodings
        H, W = h.shape[-2:]
        pos = torch.cat([
            self.col_embed[:W].unsqueeze(0).repeat(H, 1, 1),
            self.row_embed[:H].unsqueeze(1).repeat(1, W, 1),
        ], dim=-1).flatten(0, 1).unsqueeze(1)

        # propagate through the transformer
        h = self.transformer(pos + 0.1 * h.flatten(2).permute(2, 0, 1),
                             self.query_pos.unsqueeze(1)).transpose(0, 1)
        
        # finally project transformer outputs to class labels and bounding boxes
        result = {'pred_logits': self.linear_class(h), 
                  'pred_boxes': self.linear_bbox(h).sigmoid()}
        
        if return_features:
            result['features'] = h  # (batch_size, num_queries, hidden_dim)
        
        return result

# for output bounding box post-processing
def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=1)

def rescale_bboxes(out_bbox, size):
    img_w, img_h = size
    b = box_cxcywh_to_xyxy(out_bbox)
    b = b * torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32)
    return b


class DETRFeatureExtractor:
    def __init__(self, device='cuda'):
        """
        DETR feature extractor 초기화
        
        Args:
            device: 사용할 디바이스 ('cuda' or 'cpu')
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # DETRdemo 모델 로드
        self.model = DETRdemo(num_classes=91)
        state_dict = torch.hub.load_state_dict_from_url(
            'https://dl.fbaipublicfiles.com/detr/detr_demo-da2a99e9.pth',
            map_location=self.device,
            check_hash=True
        )
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        
        # 이미지 전처리 transform
        self.transform = T.Compose([
            T.Resize(800),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        print("DETRdemo model loaded")
    
    def extract_features_from_image(self, image):
        """
        단일 이미지에서 feature와 bbox를 추출
        
        Args:
            image: PIL Image 또는 numpy array
            
        Returns:
            features: 추출된 feature (num_queries, hidden_dim)
            bboxes: 추출된 bbox 좌표 (num_queries, 6) [x1, y1, x2, y2, W, H]
        """
        # PIL Image로 변환
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        
        original_size = image.size  # (width, height)
        
        # 이미지 전처리
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # 이미지 크기 체크
        assert img_tensor.shape[-2] <= 1600 and img_tensor.shape[-1] <= 1600, \
            'demo model only supports images up to 1600 pixels on each side'
        
        # DETR 모델로 추론
        with torch.no_grad():
            outputs = self.model(img_tensor, return_features=True)
        
        # Feature 추출 (num_queries, hidden_dim)
        features = outputs['features'][0].cpu().numpy()  # (100, 256)
        
        # Bbox 추출 및 변환
        # pred_boxes shape: (batch_size, num_queries, 4) in [0, 1] normalized cxcywh format
        pred_boxes = outputs['pred_boxes'][0]  # (100, 4)
        
        # cxcywh to xyxy and scale to image size
        bboxes_xyxy = rescale_bboxes(pred_boxes, original_size)  # (100, 4)
        
        # 이미지 크기 정보 추가 (기존 형식과 동일하게)
        W, H = original_size
        wh = torch.tensor([W, H], device=bboxes_xyxy.device, dtype=bboxes_xyxy.dtype).view(1, 2).repeat(bboxes_xyxy.size(0), 1)
        bboxes_xyxy_wh = torch.cat([bboxes_xyxy, wh], dim=-1)  # (100, 6)
        
        # numpy로 변환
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
            all_bboxes: 모든 프레임의 bbox 배열 (num_frames, num_queries, 6)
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
            all_bboxes = np.array(all_bboxes)  # (num_frames, num_queries, 6)
        else:
            raise ValueError(f"비디오에서 프레임을 추출할 수 없습니다: {video_path}")
        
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


def main():
    parser = argparse.ArgumentParser(description='DETRdemo를 사용하여 feature와 bbox 추출')
    parser.add_argument('--input_dir', type=str, required=True,
                        help='입력 비디오 디렉토리')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='결과를 저장할 디렉토리')
    parser.add_argument('--device', type=str, default='cuda',
                        help='사용할 디바이스 (cuda 또는 cpu)')
    parser.add_argument('--video_ext', type=str, default='.mp4',
                        help='비디오 파일 확장자')
    parser.add_argument('--num_frames', type=int, default=10,
                        help='각 비디오에서 추출할 프레임 개수 (기본값: 10)')
    
    args = parser.parse_args()
    
    # DETR extractor 초기화
    extractor = DETRFeatureExtractor(device=args.device)
    
    # 비디오 처리
    process_video_dataset(
        video_dir=args.input_dir,
        output_dir=args.output_dir,
        extractor=extractor,
        video_ext=args.video_ext,
        num_frames=args.num_frames
    )


if __name__ == '__main__':
    main()

