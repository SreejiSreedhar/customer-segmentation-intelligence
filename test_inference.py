import json
from pathlib import Path
import numpy as np
import pytest
from inference import assign
from train_demo import build
M=json.loads(Path(__file__).with_name('demo_model.json').read_text())
def test_centers():
    for i,c in enumerate(np.asarray(M['cluster_centers'])*M['scaler_scale']+M['scaler_mean']):
        k,_,d,_=assign(*c,M); assert k==i; assert d[k]<1e-10
@pytest.mark.parametrize('x', [(-1,50),(50,0),(50,101),(float('nan'),50),(50,float('inf'))])
def test_invalid(x):
    with pytest.raises(ValueError): assign(*x,M)
def test_range():
    assert assign(999,50,M)[3]
def test_retrain():
    new=build(); assert new['segment_map']==M['segment_map']; assert np.allclose(new['cluster_centers'],M['cluster_centers'])
def test_bad_model():
    with pytest.raises(ValueError): assign(50,50,dict(M,scaler_scale=[0,1]))
