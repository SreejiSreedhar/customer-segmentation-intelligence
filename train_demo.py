"""Train on independently generated fictional data, not the original dataset."""
import json
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from inference import assign

def build():
    rng = np.random.default_rng(42)
    # Deliberately invented group locations and spreads; no original data read.
    locations = np.array([[32,25],[32,76],[70,52],[115,25],[115,76]])
    names = ['Lower income / Lower score','Lower income / Higher score','Middle income / Moderate score','Higher income / Lower score','Higher income / Higher score']
    x = np.vstack([rng.normal(loc,[9,9],size=(120,2)) for loc in locations])
    x = np.clip(x,[0,1],[200,100])
    scaler = StandardScaler().fit(x)
    z = scaler.transform(x)
    km = KMeans(n_clusters=5,n_init=20,random_state=42).fit(z)
    raw = scaler.inverse_transform(km.cluster_centers_)
    mapping = {str(i): names[int(np.linalg.norm((locations-c)/scaler.scale_,axis=1).argmin())] for i,c in enumerate(raw)}
    assert len(set(mapping.values())) == 5
    m = dict(source='Independent synthetic demonstration', model_version='1.0.0', scaler_mean=scaler.mean_.tolist(),scaler_scale=scaler.scale_.tolist(),cluster_centers=km.cluster_centers_.tolist(),segment_map=mapping,feature_min=x.min(axis=0).tolist(),feature_max=x.max(axis=0).tolist(), counts=np.bincount(km.labels_,minlength=5).tolist(),samples=len(x),silhouette=float(silhouette_score(z,km.labels_)),davies_bouldin=float(davies_bouldin_score(z,km.labels_)),calinski_harabasz=float(calinski_harabasz_score(z,km.labels_)))
    assert np.array_equal([assign(*row,m)[0] for row in x],km.predict(z))
    return m
if __name__=='__main__':
    Path(__file__).with_name('demo_model.json').write_text(json.dumps(build(),indent=2,allow_nan=False))
