"""实时画面与 PNG 模板共用的特征提取。"""

import numpy as np


ART_SZ = 32
_yy, _xx = np.mgrid[0:ART_SZ, 0:ART_SZ]
ART_VALID_MASK = ~((_xx >= 20) & (_yy >= 19))
ART_FEATURE_SIZE = int(ART_VALID_MASK.sum()) * 3
ICON_SIZE = 28


def icon_mask(rgb_patch):
    a = rgb_patch.astype(np.float32)
    lum = a.mean(axis=2)
    a_max = a.max(axis=2)
    sat = (a_max - a.min(axis=2)) / np.maximum(a_max, 1.0)
    flat = lum.ravel()
    n = flat.size
    if n == ICON_SIZE * ICON_SIZE:
        # 25th percentile of 784 elements: idx = 0.25 * 783 = 195.75
        part = np.partition(flat, (195, 196))
        bg = float(part[195] + 0.75 * (part[196] - part[195]))
    else:
        bg = float(np.percentile(flat, 25))
    return ((lum > bg + 28) & (sat < 0.28)).astype(np.float32)


def art_feature(rgb_32):
    v = rgb_32[ART_VALID_MASK].reshape(-1).astype(np.float32)
    v = v - v.mean()
    nrm = float(np.linalg.norm(v))
    return v / max(nrm, 1e-5)
