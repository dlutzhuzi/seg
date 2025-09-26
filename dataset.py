import torch
from PIL import Image
import os
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import transform as T
import numpy as np
class SegmentationDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.image_paths = [os.path.join(image_dir, img) for img in os.listdir(image_dir) if img.endswith(".JPG")]
        self.mask_paths = [os.path.join(mask_dir, mask) for mask in os.listdir(mask_dir) if
                           mask.endswith(".PNG")]

        # 确保图像和掩模一一对应
        self.image_paths.sort()
        self.mask_paths.sort()
        # print(f"Found {len(self.image_paths)} images in {image_dir}")
        # print(f"Found {len(self.mask_paths)} masks in {mask_dir}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        # 读取图像和掩模
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")  # 转换为灰度图

        mask_np = np.array(mask, dtype=np.uint8)
        # 假设0表示背景，255表示前景
        one_hot_mask = np.zeros((mask_np.shape[0], mask_np.shape[1], 2), dtype=np.float32)
        one_hot_mask[:, :, 0] = (mask_np == 0).astype(np.float32)  # 背景
        one_hot_mask[:, :, 1] = (mask_np == 255).astype(np.float32)  # 前景

        # 先转换为张量再进行permute操作
        one_hot_mask_tensor = torch.from_numpy(one_hot_mask).permute(2, 0, 1)

        # 应用转换（可选）
        if self.transform:
            image, one_hot_mask_tensor = self.transform(image, one_hot_mask_tensor)

        return image, one_hot_mask_tensor, mask_np


if __name__ == '__main__':
    img_path = os.path.join('aug_data')
    mask_path = os.path.join('aug_data')
    trans = [T.ToTensor()]
    transform = T.Compose(trans)
    myDataset = SegmentationDataset(image_dir=img_path,mask_dir=mask_path,transform = transform)
    data_loader = DataLoader(myDataset, batch_size=1, shuffle=True, num_workers=1)
    for img, mask,mask_np in data_loader:
        print(f"图片形状： {img.shape}")
        print(f"标签形状： {mask.shape}")