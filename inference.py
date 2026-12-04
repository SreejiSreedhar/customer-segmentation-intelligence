"""Nearest-centroid inference using explicit, validated numerical parameters."""
import numpy as np

def assign(income, score, model):
    x = np.asarray([income, score], dtype=float)
    if x.shape != (2,) or not np.isfinite(x).all() or x[0] < 0 or not 1 <= x[1] <= 100:
        raise ValueError('Use non-negative income and a spending score from 1 to 100.')
    mean, scale, centers = (np.asarray(model[k], dtype=float) for k in ('scaler_mean','scaler_scale','cluster_centers'))
    if mean.shape != (2,) or scale.shape != (2,) or centers.shape != (5,2) or not all(np.isfinite(a).all() for a in (mean,scale,centers)) or (scale <= 0).any():
        raise ValueError('Invalid model parameters')
    distances = np.linalg.norm((x-mean)/scale-centers, axis=1)
    k = int(distances.argmin())
    outside = bool(((x < model['feature_min']) | (x > model['feature_max'])).any())
    return k, model['segment_map'][str(k)], distances, outside
