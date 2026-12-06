# CPU smoke only: route hard-coded "cuda" device strings to CPU.
import torch
_to = torch.Tensor.to
def _fix(a, k):
    a = tuple("cpu" if (isinstance(x, str) and x.startswith("cuda")) or (isinstance(x, torch.device) and x.type == "cuda") else x for x in a)
    if "device" in k and str(k["device"]).startswith("cuda"): k["device"] = "cpu"
    return a, k
def to(self, *a, **k):
    a, k = _fix(a, k); return _to(self, *a, **k)
torch.Tensor.to = to
torch.Tensor.cuda = lambda self, *a, **k: self
_mto = torch.nn.Module.to
def mto(self, *a, **k):
    a, k = _fix(a, k); return _mto(self, *a, **k)
torch.nn.Module.to = mto
torch.nn.Module.cuda = lambda self, *a, **k: self
