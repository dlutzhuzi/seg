import os
import torch
from confusionMat import compute_mIoU, show_results
from confusionMat import ConfusionMatrix

def evaluate(model, data_loader, device, num_classes):
    model.eval()
    confmat = ConfusionMatrix(num_classes)
    #dice = utils.DiceCoefficient(num_classes=num_classes, ignore_index=255)

    with torch.no_grad():
        for image, target, target_np in data_loader:
            image, target, target_np = image.to(device), target.to(device), target_np.to(device)
            pred = model(image)

            confmat.update(target.argmax(1).flatten(), pred.argmax(1).flatten())

        confmat.reduce_from_all_processes()

    return confmat