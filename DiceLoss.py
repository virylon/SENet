from torch.autograd import Variable
import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceLoss(nn.Module):
    def __init__(self, n_classes=2):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    def forward(self, inputs, target, activation="softmax"):
        if activation == "sigmoid":
            inputs = torch.sigmoid(inputs)
            target = target.float()
        elif activation == "softmax":
            inputs = F.softmax(inputs, dim=1)
            if target.shape[1] == 1:
                target = F.one_hot(target.squeeze(1).long(), num_classes=self.n_classes)
                target = target.permute(0, 3, 1, 2).float()
        inputs = inputs.reshape(-1)
        target = target.reshape(-1).float()
        smooth = 1e-5
        intersection = (inputs * target).sum()
        dice = (2.0 * intersection + smooth) / (inputs.sum() + target.sum() + smooth)
        if activation == "sigmoid":
            base_loss = F.binary_cross_entropy(inputs, target, reduction="mean")
        else:
            base_loss = F.binary_cross_entropy(inputs, target, reduction="mean")
        return base_loss + (1 - dice)

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=2.0, reduction="mean"):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, inputs, targets):
        targets = targets.float()
        bce_loss = self.bce(inputs, targets)
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss

class structure_loss(nn.Module):
    def __init__(self):
        super(structure_loss, self).__init__()

    def forward(self, pred, mask):
        mask = mask.float()
        edge_small = torch.abs(
            F.avg_pool2d(mask, kernel_size=5, stride=1, padding=2) - mask
        )
        edge_mid = torch.abs(
            F.avg_pool2d(mask, kernel_size=15, stride=1, padding=7) - mask
        )
        edge_large = torch.abs(
            F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask
        )
        weit = 1 + 5 * (edge_small + 0.5 * edge_mid + 0.25 * edge_large)
        wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction="none")
        wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))
        input_sigmoid = torch.sigmoid(pred)
        num = mask.size(0)
        input_flat = input_sigmoid.view(num, -1)
        target_flat = mask.view(num, -1)
        smooth = 1e-5
        intersection = input_flat * target_flat
        dice = (2.0 * intersection.sum(1) + smooth) / (
            input_flat.sum(1) + target_flat.sum(1) + smooth
        )
        dice = 1 - dice.sum() / num
        loss = (wbce + dice).mean()
        return loss

def lovasz_grad(gt_sorted):
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jaccard = 1.0 - intersection / union
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard

def lovasz_hinge_flat(logits, labels):
    if len(labels) == 0:
        return logits.sum() * 0.0
    signs = 2.0 * labels.float() - 1.0
    errors = 1.0 - logits * Variable(signs)
    errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
    perm = perm.data
    gt_sorted = labels[perm]
    grad = lovasz_grad(gt_sorted)
    loss = torch.dot(F.relu(errors_sorted), Variable(grad))
    return loss

class LovaszLoss(nn.Module):
    def __init__(self):
        super(LovaszLoss, self).__init__()

    def forward(self, logits, targets):
        logits = logits.view(-1)
        targets = targets.view(-1)
        return lovasz_hinge_flat(logits, targets)
