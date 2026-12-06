from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

SRC = Path('data/v42/guard_service_metrics.csv')
OUT = Path('data/v42/temporal')
SERVICES = ['Database','Cache','Storage','Application_Server','API_Gateway']
DEFECTS = ['corrupted_payload','high_latency','request_overload','service_failure','stale_data','resource_exhaustion']
FEATURES = ['cpu_usage','requests','latency_ms','error_rate','available','payload_validity','payload_age_hours','cost_usd']
WINDOW, HORIZON = 6, 4

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    labels = ['label_'+d for d in DEFECTS]
    future = ['future_cascade_'+d for d in DEFECTS]
    timing = ['timing_'+d for d in DEFECTS]
    df = pd.read_csv(SRC, usecols=['scenario_id','hour','service','future_target_valid']+FEATURES+labels+future+timing)
    assert not df.duplicated(['scenario_id','hour','service']).any()
    assert set(df.service)==set(SERVICES)
    ids = np.sort(df.scenario_id.unique())
    hours = np.sort(df.hour.unique())
    assert np.array_equal(hours,np.arange(len(hours)))
    idx = pd.MultiIndex.from_product([ids,hours,SERVICES],names=['scenario_id','hour','service'])
    df = df.set_index(['scenario_id','hour','service']).reindex(idx)
    assert not df.isna().any().any(), 'Missing observations or values'
    n,h,s = len(ids),len(hours),len(SERVICES)
    x = df[FEATURES].to_numpy(dtype=np.float32).reshape(n,h,s,-1)
    assert np.isfinite(x).all()
    y = df[labels].to_numpy(dtype=np.int8).reshape(n,h,s,6)
    f = df[future].to_numpy(dtype=np.int8).reshape(n,h,s,6)
    t = df[timing].to_numpy(dtype=np.int8).reshape(n,h,s,6)
    valid = df.future_target_valid.to_numpy().reshape(n,h,s)
    anchors = np.arange(WINDOW-1,h-HORIZON)
    assert len(anchors)>0 and (valid[:,anchors]==1).all()
    assert np.isin(y,[0,1]).all() and np.isin(f[:,anchors],[0,1]).all()
    assert np.array_equal(t[:,anchors]>0,f[:,anchors]==1)
    assert np.isin(t[:,anchors],[-1,1,2,3,4]).all()
    order = np.random.default_rng(42).permutation(n)
    a,b=int(n*.7),int(n*.85)
    splits={'train':order[:a],'validation':order[a:b],'test':order[b:]}
    assert all(len(v)>0 for v in splits.values())
    scaler=StandardScaler().fit(x[splits['train'],:h-HORIZON].reshape(-1,len(FEATURES)))
    joblib.dump(scaler,OUT/'scaler.pkl')
    edge_index=np.array([[0,1,2,3],[3,3,3,4]],dtype=np.int64)
    np.save(OUT/'edge_index.npy',edge_index)
    config=dict(features=FEATURES,services=SERVICES,defects=DEFECTS,window=WINDOW,horizon=HORIZON,seed=42,split_ids={})
    print('CLOUDGRAPH AI V4.2 - TEMPORAL PREPROCESSING')
    for name,ix in splits.items():
        # Store each hour once; training loader will slice six-hour windows.
        z=scaler.transform(x[ix].reshape(-1,len(FEATURES))).reshape(len(ix),h,s,-1).astype(np.float32)
        assert np.isfinite(z).all()
        np.savez(OUT/f'{name}.npz',x=z[:,:h-HORIZON],current_defects=y[ix][:,anchors],future_cascade=f[ix][:,anchors],timing=t[ix][:,anchors],scenario_ids=ids[ix],anchor_hours=anchors)
        config['split_ids'][name]=ids[ix].tolist()
        print(name.upper(), '| Scenarios:',len(ix),'| Graph sequences:',len(ix)*len(anchors),'| Input shape:',z[:,:h-HORIZON].shape)
        print('Future positive nodes:',int((f[ix][:,anchors].max(axis=-1)==1).sum()))
    assert len(set(sum(config['split_ids'].values(),[])))==n
    (OUT/'config.json').write_text(json.dumps(config,indent=2))
    print('Scenario overlap: 0')
    print('Scaler fitted on training scenarios only')
    print('TEMPORAL PREPROCESSING COMPLETED')
    print('Files saved in:',OUT)

if __name__=='__main__':
    main()

