
import torch
import torch.nn.functional as F
def criterion(inputs, target,mask_np, loss_weight=None, num_classes: int = 2):

    #loss = nn.functional.cross_entropy(inputs, target.long(),  weight=loss_weight)
    loss = Focal_Loss(inputs,mask_np,loss_weight,num_classes=2)

    # dice_target = build_target(target, num_classes)
    #loss += dice_loss(inputs, target, multiclass=True)
    inputs = torch.softmax(inputs,-1)
    loss += Dice_loss(inputs,target)

    return loss

def Focal_Loss(inputs, target, cls_weights, num_classes=2, alpha=0.5, gamma=2):
    n, c, h, w = inputs.size()
    nt, ht, wt = target.size()
    if h != ht and w != wt:
        inputs = F.interpolate(inputs, size=(ht, wt), mode="bilinear", align_corners=True)

    temp_inputs = inputs.transpose(1, 2).transpose(2, 3).contiguous().view(-1, c)
    temp_target = target.view(-1)

    temp_target = torch.where(temp_target >= 2, torch.tensor(1, dtype=torch.long), temp_target)

    logpt  = -F.cross_entropy(temp_inputs, temp_target,weight=cls_weights, reduction='none')
    pt = torch.exp(logpt)
    if alpha is not None:
        logpt *= alpha
    loss = -((1 - pt) ** gamma) * logpt
    loss = loss.mean()
    return loss


def Dice_loss(inputs, target, beta=1, smooth=1e-5):
    intersection = (inputs * target).sum(dim=[2, 3])

    # 计算各自的平方和（用于计算并集）
    sq_sum_input = inputs.pow(2).sum(dim=[2, 3])
    sq_sum_target = target.pow(2).sum(dim=[2, 3])

    # 计算并集
    union = sq_sum_input + sq_sum_target - intersection

    # 计算Dice系数
    dice_coeff = (2. * intersection + smooth) / (union + smooth)

    # Dice损失是Dice系数的反向
    dice_loss = 1 - dice_coeff.mean()

    return dice_loss