"""Learn weak ellipse geometry from signed residual centreline profiles.

Input features are label-free. The downstream regressor uses Train weak labels.
Do not describe this extension as fully unsupervised segmentation.
"""
from __future__ import annotations
import argparse
import json
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.model_selection import StratifiedKFold
import hw2
import optimize_hw2 as v2
import multiscale_hw2 as multi
import bottleneck_hw2 as diagnostic

OUT = hw2.RESULTS / 'signedcurve_v5'


def profile_features(signed, component):
    center, vectors = np.asarray(component['center']), np.asarray(component['vectors'])
    short, long = component['axes']
    scale = max(long, 1.)
    radius = int(np.ceil(long+12))
    lo = np.maximum(np.floor(center).astype(int)-radius, 0)
    hi = np.minimum(np.ceil(center).astype(int)+radius+1, 512)
    yy, xx = np.mgrid[lo[0]:hi[0], lo[1]:hi[1]]
    pos = np.stack((yy-center[0], xx-center[1]), -1) @ vectors
    v, u = pos[...,0], pos[...,1]/scale
    local = signed[lo[0]:hi[0], lo[1]:hi[1]]
    support = (np.abs(v)<short+5)&(np.abs(u)<1.1)
    massmaps=[np.maximum(sign*local-.005,0)**2*support for sign in (1,-1)]
    centers=[float(np.sum(v*w)/max(w.sum(),1e-12)) for w in massmaps]
    orientation = 1. if centers[0]>=centers[1] else -1.
    v = v*orientation/scale
    output=[]
    for w in massmaps:
        positions,means,widths,masses=[],[],[],[]
        for position in np.linspace(-.9,.9,19):
            weights=w*(np.abs(u-position)<.07)
            mass=weights.sum()
            if mass>1e-8:
                mean=float(np.sum(v*weights)/mass)
                positions.append(position);means.append(mean)
                widths.append(float(np.sqrt(np.sum((v-mean)**2*weights)/mass)))
                masses.append(float(mass))
        if len(positions)<6:
            output.extend([0.]*10)
            continue
        # Even polynomial terms retain curvature polarity; odd terms are sign invariant.
        p=np.polynomial.polynomial.polyfit(positions,means,4,w=np.sqrt(masses))
        fitted=np.polynomial.polynomial.polyval(positions,p)
        output.extend([float(p[0]),abs(float(p[1])),float(p[2]),abs(float(p[3])),float(p[4]),
                       float(np.average(widths,weights=masses)),float(np.sqrt(np.average((fitted-means)**2,weights=masses))),
                       float(np.sum(w))/scale, float(np.max(w)), float(np.average(np.abs(positions),weights=masses))])
    return output


def prepare():
    hw2.seed_everything()
    entries=v2.read(multi.OUT/'validation_components.json')
    a=np.load(v2.CACHE/'denoise_seed42.npy',mmap_mode='r')
    b=np.load(v2.CACHE/'denoise_seed123.npy',mmap_mode='r')
    for i,e in enumerate(entries):
        signed=(a[i]+b[i])/2
        for c in e['components']:
            c['signed_profile']=profile_features(signed,c)
    hw2.write_json(OUT/'validation_components.json',entries)
    print('Prepared label-free signed profiles for',len(entries),'Train validation images',flush=True)


def inputs(c,feature):
    base=multi.inputs(c,'ratio_kernel')
    p=c['signed_profile']
    if feature=='compact':
        return base+[p[i] for i in (0,2,4,5,10,12,14,15)]
    if feature=='profile':
        return base+p
    if feature=='curvature':
        return base+[p[i] for i in (2,4,12,14)]
    return base


class GeometryRegressor:
    def fit(self,components,targets,config):
        self.config=config.copy()
        x=np.asarray([inputs(c,config['features']) for c in components])
        self.scaler=StandardScaler().fit(x)
        z=self.scaler.transform(x)
        y=np.asarray(targets)
        self.mean=y.mean(0)
        self.kernel=KernelRidge(alpha=config['alpha'],kernel='rbf',gamma=config['gamma_factor']/x.shape[1]).fit(z,y-self.mean)
        return self

    def predict_components(self,components):
        x=np.asarray([inputs(c,self.config['features']) for c in components])
        return self.kernel.predict(self.scaler.transform(x))+self.mean


def fit(entries,indices,config):
    base_config={**diagnostic.BASE, **config}
    _,classifier,pose=multi.fit(entries,indices,base_config)
    components,targets=[],[]
    for i in indices:
        e=entries[i]
        j=e.get('diagnostic_nearest_component')
        if j is None:
            continue
        c=e['components'][j]
        if np.linalg.norm(np.asarray(c['center'])-e['label_geometry']['center'])>10:
            continue
        components.append(c)
        targets.append(np.asarray(e['label_geometry']['axes'])/max(c['axes'][1],1.))
    return GeometryRegressor().fit(components,targets,config),classifier,pose


def predict(entry,models,config):
    regressor,classifier,pose=models
    # Adapter provides predictions in exactly the old renderer's component order.
    components=[c for c in entry['components'] if multi.eligible(c) and
                (classifier is None or classifier.predict_proba([multi.inputs(c,'shape')])[0,1]>=.5)]
    if not components:
        return np.zeros((512,512),bool)
    values=iter(regressor.predict_components(components))
    class Adapter:
        def predict(self,x):
            return np.asarray([next(values)])
    return diagnostic.render(diagnostic.shapes({'components':components},(Adapter(),None,pose),{**diagnostic.BASE,**config}))


def metrics(entries,truth,indices,models,config):
    counts=np.zeros(4,np.int64)
    for i in indices:
        counts+=v2.direct_metrics(predict(entries[i],models,config),truth[i])
    return counts


def candidates():
    return [dict(features=f,alpha=a,gamma_factor=.25) for f in ('base','curvature','compact','profile') for a in (.001,.01,.1)]


def probe():
    hw2.seed_everything()
    entries=v2.read(OUT/'validation_components.json')
    truth=np.load(v2.CACHE/'truth.npy',mmap_mode='r')
    folds=list(StratifiedKFold(5,shuffle=True,random_state=20261006).split(entries,[e['defective'] for e in entries]))
    rows=[]
    for config in candidates():
        held,trained=np.zeros(4,np.int64),np.zeros(4,np.int64)
        for train,val in folds:
            model=fit(entries,train,config)
            held+=metrics(entries,truth,val,model,config)
            trained+=metrics(entries,truth,train,model,config)
        row={'config':config,'out_of_fold':hw2.confusion_metrics(*held),'fitting':hw2.confusion_metrics(*trained)}
        rows.append(row)
        hw2.write_json(OUT/'exploration.json',{'exploratory_not_nested':True,'official_test_loaded':False,'rows':rows})
        print(json.dumps(row),flush=True)


def validate(seed,filename):
    hw2.seed_everything()
    entries=v2.read(OUT/'validation_components.json')
    truth=np.load(v2.CACHE/'truth.npy',mmap_mode='r')
    labels=np.array([e['defective'] for e in entries])
    rows=[];pooled=np.zeros(4,np.int64)
    for fold,(train,val) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(entries,labels)):
        inner=list(StratifiedKFold(3,shuffle=True,random_state=9800+fold).split(train,labels[train]))
        scores=[]
        for config in candidates():
            count=np.zeros(4,np.int64)
            for a,b in inner:
                model=fit(entries,train[a],config)
                count+=metrics(entries,truth,train[b],model,config)
            scores.append({'config':config,**hw2.confusion_metrics(*count)})
        config=max(scores,key=lambda x:x['f1'])['config']
        model=fit(entries,train,config)
        held=metrics(entries,truth,val,model,config)
        trained=metrics(entries,truth,train,model,config)
        pooled+=held
        row={'fold':fold,'selected':config,'inner_candidates':scores,'fitting_indices':train.tolist(),
             'held_out_indices':val.tolist(),'fitting':hw2.confusion_metrics(*trained),'held_out':hw2.confusion_metrics(*held)}
        rows.append(row)
        hw2.write_json(OUT/filename,{'fold_seed':seed,'folds':rows,'out_of_fold':hw2.confusion_metrics(*pooled),
                                    'protocol':'Five outer folds; three inner folds select feature family and regularization. Conditional on prior validation reuse. Official Test never loaded.'})
        print(json.dumps({'fold':fold,'config':config,'held':row['held_out']['f1'],'fit':row['fitting']['f1'],'pooled':hw2.confusion_metrics(*pooled)['f1']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','probe','validate'])
    p.add_argument('--seed',type=int,default=20261006)
    p.add_argument('--output-file',default='nested_cv.json')
    args=p.parse_args()
    if '/' in args.output_file or '\\' in args.output_file:
        p.error('output-file must be a filename')
    {'prepare':prepare,'probe':probe,'validate':lambda:validate(args.seed,args.output_file)}[args.command]()
