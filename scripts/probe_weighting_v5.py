"""Validation-only area weighting and bagging; fixed candidate grid."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import json
import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
import hw2
import optimize_hw2 as v2
import multiscale_hw2 as multi
import bottleneck_hw2 as diag


class WeightedKernel:
    def fit(self,x,y,w,alpha,bag):
        self.scaler=StandardScaler().fit(x)
        x=self.scaler.transform(x)
        self.mean=np.average(y,axis=0,weights=w)
        self.estimators=[]
        rng=np.random.default_rng(319)
        for k in range(9 if bag else 1):
            index=rng.choice(len(x),int(.8*len(x)),replace=False) if bag else np.arange(len(x))
            model=KernelRidge(alpha=alpha,kernel='rbf',gamma=.25/x.shape[1])
            model.fit(x[index],y[index]-self.mean,sample_weight=w[index])
            self.estimators.append(model)
        return self
    def predict(self,x):
        z=self.scaler.transform(x)
        return self.mean+np.mean([m.predict(z) for m in self.estimators],axis=0)


def main():
    entries,truth=diag.load()
    labels=np.array([e['defective'] for e in entries])
    folds=list(StratifiedKFold(5,shuffle=True,random_state=20261006).split(entries,labels))
    rows=[]
    configs=[dict(power=p,alpha=a,bag=False) for p in (1.,2.) for a in (.001,.01,.1)]
    configs += [dict(power=0.,alpha=a,bag=True) for a in (.001,.01)]
    for config in configs:
        held,trained=np.zeros(4,np.int64),np.zeros(4,np.int64)
        for train,val in folds:
            models=list(multi.fit(entries,train,diag.BASE))
            x,y,weights=[],[],[]
            for i in train:
                e=entries[i];j=e.get('diagnostic_nearest_component')
                if j is None:continue
                c=e['components'][j]
                if np.linalg.norm(np.asarray(c['center'])-e['label_geometry']['center'])>10:continue
                long=max(c['axes'][1],1.)
                x.append(multi.inputs(c,'ratio_kernel'))
                y.append(np.asarray(e['label_geometry']['axes'])/long)
                weights.append(long**config['power'])
            weights=np.asarray(weights);weights/=weights.mean()
            models[0]=WeightedKernel().fit(x,np.asarray(y),weights,config['alpha'],config['bag'])
            held+=multi.metrics(entries,truth,val,models,diag.BASE)
            trained+=multi.metrics(entries,truth,train,models,diag.BASE)
        row={'config':config,'out_of_fold':hw2.confusion_metrics(*held),'fitting':hw2.confusion_metrics(*trained)}
        rows.append(row)
        hw2.write_json(diag.OUT/'weighting_probe.json',{'exploratory_not_nested':True,'official_test_loaded':False,'rows':rows})
        print(json.dumps(row),flush=True)

if __name__=='__main__':main()
