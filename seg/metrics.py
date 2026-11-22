import torch


class ConfMat:
    def __init__(self, n, ignore_index=255):
        self.n, self.ignore = n, ignore_index
        self.m = torch.zeros(n, n, dtype=torch.long)

    def update(self, pred, target):
        k = target != self.ignore
        idx = target[k] * self.n + pred[k]
        self.m += torch.bincount(idx.cpu(), minlength=self.n**2).view(self.n, self.n)

    def iou(self):  # per class; nan if class absent in both pred and gt
        m = self.m.double()
        tp = m.diag()
        return tp / (m.sum(0) + m.sum(1) - tp)

    def miou(self):
        return torch.nanmean(self.iou()).item()

    def acc(self):
        return (self.m.diag().sum() / self.m.sum().clamp(min=1)).item()


@torch.no_grad()
def evaluate(model, loader, cfg, dev):
    model.eval()
    cm = ConfMat(len(cfg["classes"]), cfg["data"]["ignore_index"])
    for x, y in loader:
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            pred = model(x.to(dev)).argmax(1)
        cm.update(pred.cpu(), y)
    return cm
