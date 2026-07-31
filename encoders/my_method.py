"""하이브리드 — CLIP(내용·색·구도) + Gram(붓결·질감)을 합친다.
목적: 리더보드 1등이 아니라, '어떻게 합쳐야 진짜 합쳐지나'를 눈으로 보는 것.
ALPHA 로 두 블록의 비중을 조절한다. 0=Gram만, 1=CLIP만, 0.5=반반.
"""
import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor
import torchvision.transforms as T
from torchvision.models import vgg19, VGG19_Weights

_dev = "cuda" if torch.cuda.is_available() else "cpu"

# ---- CLIP ----
_clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(_dev).eval()
_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# ---- Gram(VGG19) ----
_vgg = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features.to(_dev).eval()
for _p in _vgg.parameters():
    _p.requires_grad_(False)
LAYERS = {1, 6, 11, 20}
_norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
_resize = T.Compose([T.Resize(320), T.CenterCrop(320)])

# ★ 여기가 핵심 손잡이 — 두 블록의 비중
ALPHA = 0.3          # CLIP 비중. 실험: 0.0 / 0.3 / 0.5 / 0.7 / 1.0
NORMALIZE_EACH = True   # False 로 바꿔서 '정규화 안 하면 어떻게 되나' 직접 보기


def _clip_vec(imgs):
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs), 32):
            b = _proc(images=imgs[i:i+32], return_tensors="pt").to(_dev)
            f = _clip.get_image_features(**b)
            out.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
    return np.concatenate(out).astype("float32")


def _gram_vec(imgs, bs=16):
    outs, maxi = [], max(LAYERS)
    with torch.no_grad():
        for i in range(0, len(imgs), bs):
            x = torch.stack([_norm(T.functional.to_tensor(_resize(im)))
                             for im in imgs[i:i+bs]]).to(_dev)
            per = []
            for li, layer in enumerate(_vgg):
                x = layer(x)
                if li in LAYERS:
                    B, C, H, W = x.shape
                    f = x.reshape(B, C, H*W)
                    G = torch.bmm(f, f.transpose(1, 2)) / (C*H*W)
                    t = torch.triu_indices(C, C)
                    g = G[:, t[0], t[1]]
                    per.append(g / (g.norm(dim=1, keepdim=True) + 1e-8))
                if li >= maxi:
                    break
            v = torch.cat(per, 1)
            outs.append((v / (v.norm(dim=1, keepdim=True) + 1e-8)).cpu().numpy())
    return np.concatenate(outs).astype("float32")


def encode(images):
    c = _clip_vec(images)          # (N, 512)
    g = _gram_vec(images)          # (N, 174560)
    if NORMALIZE_EACH:
        c = c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-8)
        g = g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-8)
        # 블록 비중을 명시적으로 — 차원 수 지배를 막는 자리
        c = c * ALPHA
        g = g * (1.0 - ALPHA)
    return np.concatenate([c, g], axis=1).astype("float32")
