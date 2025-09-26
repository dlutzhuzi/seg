import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import SegmentationDataset
import os
import transform as T
import datetime
from train_utils import criterion
from get_eval import evaluate
from base_models import create_model
from segmentation_models_pytorch.losses import TverskyLoss

# 设置随机种子以保证结果可复现
seed = 42
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
import random
random.seed(seed)
import numpy as np
np.random.seed(seed)


# 假设设备为CUDA（如果有可用的GPU）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
train_from_last = False
# 初始化模型、损失函数和优化器
model_name = 'deeplabv3'
#model_name = 'unetplusplus'
#model_name = 'attention_unet'
base_model = create_model(model_name)

#model = UNet().to(device)
model = base_model.to(device)

optimizer = optim.Adam(model.parameters(), lr=0.001)
#scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=0)
start_epoch = 0
best_iou = 0.0
if(train_from_last):
    save_file = torch.load("save_weight/best_model.pth",map_location='cpu')
    model.load_state_dict(save_file["model"])
    optimizer.load_state_dict(save_file["optimizer"])
    start_epoch = save_file["epoch"]
    best_iou = save_file["best_iou"]

# 数据加载器
#img_path = os.path.join('data','flu','img')
#mask_path = os.path.join('data','flu','mask')
# valid_img_path = os.path.join('data','flu','val','img')
# valid_mask_path = os.path.join('data','flu','val','mask')

#img_path = os.path.join('aug_data')
#mask_path = os.path.join('aug_data')
#valid_img_path = os.path.join('data','flu','val')
#valid_mask_path = os.path.join('data','flu','val')


# img_path = os.path.join('data', 'flu', 'aug_JPGandPNG','train')
# mask_path = os.path.join('data', 'flu', 'aug_JPGandPNG','train')
# valid_img_path = os.path.join('data','flu', 'aug_JPGandPNG','val')
# valid_mask_path = os.path.join('data','flu','aug_JPGandPNG','val')

# img_path = os.path.join('data', 'full', 'aug_JPGandPNG','train')
# mask_path = os.path.join('data', 'full', 'aug_JPGandPNG','train')
# valid_img_path = os.path.join('data','full', 'aug_JPGandPNG','val')
# valid_mask_path = os.path.join('data','full','aug_JPGandPNG','val')

img_path = os.path.join('data', 'early', 'aug_JPGandPNG','train')
mask_path = os.path.join('data', 'early', 'aug_JPGandPNG','train')
valid_img_path = os.path.join('data','early', 'aug_JPGandPNG','val')
valid_mask_path = os.path.join('data','early','aug_JPGandPNG','val')

trans = [T.ToTensor()]
transform = T.Compose(trans)

def worker_init_fn(worker_id):
    np.random.seed(seed + worker_id)
train_dataset = SegmentationDataset(image_dir=img_path,mask_dir=mask_path,transform = transform)
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True,
                          pin_memory=True if torch.cuda.is_available() else False,
                          num_workers=0,worker_init_fn=worker_init_fn)
valid_dataset = SegmentationDataset(valid_img_path,valid_mask_path,transform)
valid_loader = DataLoader(valid_dataset,batch_size=4,shuffle=True,
                          pin_memory=True if torch.cuda.is_available() else False,
                          num_workers=0,worker_init_fn=worker_init_fn)
# 训练函数

def train(model, device, train_loader, optimizer, num_epochs=25):
    with open('training_log.txt', 'w') as log_file:
        global best_iou
        model.train()
        print(f"start_epoch: {start_epoch}\n")
        log_file.write(f"start_epoch: {start_epoch}\n\n")
        for epoch in range(num_epochs):
            total_loss = 0
            model.train()
            for images, masks,mask_np in train_loader:
                images = images.to(device)
                masks = masks.to(device)
                mask_np = mask_np.to(device)

                optimizer.zero_grad()
                outputs = model(images)

                #outputs = torch.sigmoid(outputs)  # 应用sigmoid以获取概率
                #loss = dice_loss(outputs, masks)
                loss_weight = torch.as_tensor([1.0, 30.0], device=device)
                loss = criterion(outputs,masks,mask_np,loss_weight)
                loss.backward()
                optimizer.step()
                total_loss += loss.item() * images.size(0)

            avg_loss = total_loss / len(train_loader.dataset)
            current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(
                    f'{current_time} - Epoch [{epoch + 1}/{num_epochs}]'
                    f', Loss: {avg_loss:.4f}')
            log_file.write(
                f'{current_time} - Epoch [{epoch + 1}/{num_epochs}]'
                f', Loss: {avg_loss:.4f}\n'
            )

            mat = evaluate(model,valid_loader,device,num_classes=2)
            val_info = str(mat)
            print(val_info)
            log_file.write(val_info + '\n\n')
            _, _, iu, _, _, _ = mat.compute()
            mean_iou = iu.mean().item()

            # 如果当前epoch的平均IoU超过了历史最佳，则保存模型
            if mean_iou > best_iou:
                best_iou = mean_iou
                save_file = {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch + start_epoch,
                    "best_iou": best_iou
                }
                torch.save(save_file, "save_weight/best_model.pth")
                print(f"New best IoU: {best_iou:.4f}. Model saved.\n")
                log_file.write(f"New best IoU: {best_iou:.4f}. Model saved.\n\n")

if __name__ == '__main__':
    train(model, device, train_loader, optimizer, num_epochs=30)