"""Fold-fitted residual patch representation for few-example ellipse calibration."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
import hw2
import optimize_hw2 as v2
import multiscale_hw2 as multi
import geometry_hw2 as geom
import bottleneck_hw2 as diag

OUT=hw2.RESULTS/'patchkernel_v6'
CACHE=hw2.ROOT/'.cache/patchkernel_v6'
H,W=32,64


def patch_vector(signed,agreement,c):
    scale=max(c['axes'][1],1.)
    v,u=np.meshgrid(np.linspace(-.55,.55,H),np.linspace(-1.1,1.1,W),indexing='ij')
    coords=np.asarray(c['center'])[:,None,None]+np.einsum('ab,bhw->ahw',c['vectors'],np.stack([v,u]))*scale
    r=map_coordinates(signed,coords,order=1,mode='reflect')
    s=map_coordinates(agreement,coords,order=1,mode='reflect')
    pos,neg=np.maximum(r-.01,0),np.maximum(-r-.01,0)
    direction=float((v*pos**2).sum()/max((pos**2).sum(),1e-10)-(v*neg**2).sum()/max((neg**2).sum(),1e-10))
    x=np.stack([pos,neg,np.maximum(s-.02,0)])
    x/=np.maximum(np.sqrt(np.mean(x*x,axis=(1,2),keepdims=True)),.005)
    if direction<0:x=x[:,::-1]
    return x.reshape(-1).astype(np.float32)


def prepare():
    entries=v2.read(multi.OUT/'validation_components.json')
    a=np.load(v2.CACHE/'denoise_seed42.npy',mmap_mode='r');b=np.load(v2.CACHE/'denoise_seed123.npy',mmap_mode='r')
    agreement=np.load(v2.CACHE/'ensemble.npy',mmap_mode='r')
    rows=[];manifest=[]
    for i,e in enumerate(entries):
        signed=(a[i]+b[i])/2
        for j,c in enumerate(e['components']):
            if multi.eligible(c):rows.append(patch_vector(signed,agreement[i],c));manifest.append([i,j])
    CACHE.mkdir(parents=True,exist_ok=True)
    np.save(CACHE/'patches.npy',np.asarray(rows))
    hw2.write_json(OUT/'manifest.json',manifest)
    print('Prepared',len(rows),'patch descriptors without labels',flush=True)


def load():
    hw2.seed_everything()
    entries=v2.read(multi.OUT/'validation_components.json')
    vectors=np.load(CACHE/'patches.npy')
    for (i,j),vector in zip(v2.read(OUT/'manifest.json'),vectors):entries[i]['components'][j]['patch_vector']=vector
    return entries,np.load(v2.CACHE/'truth.npy',mmap_mode='r')


def mirror(x):
    return x.reshape(-1,3,H,W)[:,:,:,::-1].reshape(len(x),-1)


class PatchRegressor:
    def fit(self,components,y,config):
        self.config=config
        x=np.asarray([multi.inputs(c,'ratio_kernel') for c in components])
        self.scaler=StandardScaler().fit(x)
        z=self.scaler.transform(x)
        self.pca=None
        if config['patch_weight']>0:
            pixels=np.asarray([c['patch_vector'] for c in components])
            self.pca=PCA(n_components=8,whiten=True,svd_solver='randomized',random_state=42).fit(np.r_[pixels,mirror(pixels)])
            p=self.pca.transform(pixels)*np.sqrt(config['patch_weight'])
            q=self.pca.transform(mirror(pixels))*np.sqrt(config['patch_weight'])
            z=np.r_[np.c_[z,p],np.c_[z,q]]
            y=np.r_[y,y]
        self.mean=np.mean(y,axis=0)
        self.regressor=KernelRidge(alpha=config['alpha'],kernel='rbf',gamma=.03125).fit(z,y-self.mean)
        return self

    def predict_components(self,components):
        x=np.asarray([multi.inputs(c,'ratio_kernel') for c in components])
        z=self.scaler.transform(x)
        if self.pca is None:return self.regressor.predict(z)+self.mean
        pixels=np.asarray([c['patch_vector'] for c in components])
        p=self.pca.transform(pixels)*np.sqrt(self.config['patch_weight'])
        q=self.pca.transform(mirror(pixels))*np.sqrt(self.config['patch_weight'])
        return (self.regressor.predict(np.c_[z,p])+self.regressor.predict(np.c_[z,q]))/2+self.mean


def fit(entries,indices,config):
    _,classifier,pose=multi.fit(entries,indices,diag.BASE)
    components=[];y=[]
    for i in indices:
        e=entries[i];j=e.get('diagnostic_nearest_component')
        if j is None:continue
        c=e['components'][j]
        if not multi.eligible(c) or np.linalg.norm(np.asarray(c['center'])-e['label_geometry']['center'])>10:continue
        components.append(c);y.append(np.asarray(e['label_geometry']['axes'])/max(c['axes'][1],1.))
    return PatchRegressor().fit(components,np.asarray(y),config),classifier,pose


def predict(e,models):
    model,classifier,pose=models
    selected=[c for c in e['components'] if multi.eligible(c) and classifier.predict_proba([multi.inputs(c,'shape')])[0,1]>=.5]
    if not selected:return np.zeros((512,512),bool)
    outputs=model.predict_components(selected)
    shapes=[]
    for c,value in zip(selected,outputs):
        vectors=np.asarray(c['vectors']);p=pose.predict([geom.features(c,'pose')])[0]
        a=np.clip(p[4],-.4,.4)
        shapes.append({**c,'center':np.asarray(c['center'])+np.clip(p[2:4],-10,10)@vectors.T,
                       'axes':np.clip(value*max(c['axes'][1],1.),[2,4],[50,120]),
                       'vectors':vectors@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])})
    return v2.ellipse_prediction(shapes,12,0,0,1.5)


def counts(entries,truth,indices,models):
    return np.asarray([v2.direct_metrics(predict({'components':entries[i]['components']},models),truth[i]) for i in indices])


def candidates():
    return [{'patch_weight':0.,'alpha':.01}]+[{'patch_weight':w,'alpha':a} for w in (.05,.2,.5) for a in (.001,.01)]


def probe():
    entries,truth=load();labels=[e['defective'] for e in entries]
    folds=list(StratifiedKFold(5,shuffle=True,random_state=20261006).split(entries,labels))
    rows=[]
    for config in candidates():
        held=np.zeros(4,np.int64);fitting=np.zeros(4,np.int64)
        for a,b in folds:
            models=fit(entries,a,config)
            held+=counts(entries,truth,b,models).sum(0);fitting+=counts(entries,truth,a,models).sum(0)
        row={'config':config,'held_out':hw2.confusion_metrics(*held),'fitting':hw2.confusion_metrics(*fitting)}
        rows.append(row);hw2.write_json(OUT/'exploration.json',{'exploratory_not_nested':True,'official_test_loaded':False,'rows':rows})
        print(json.dumps({'config':config,'held':row['held_out']['f1'],'fit':row['fitting']['f1']}),flush=True)


def validate(seed,filename):
    entries,truth=load();labels=np.array([e['defective'] for e in entries]);reports=[];pooled=np.zeros(4,np.int64)
    for fold,(train,val) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(entries,labels)):
        inner=list(StratifiedKFold(3,shuffle=True,random_state=9900+fold).split(train,labels[train]));scores=[]
        for config in candidates():
            total=np.zeros(4,np.int64)
            for a,b in inner:total+=counts(entries,truth,train[b],fit(entries,train[a],config)).sum(0)
            scores.append({'config':config,**hw2.confusion_metrics(*total)})
        config=max(scores,key=lambda r:r['f1'])['config']
        models=fit(entries,train,config);hc=counts(entries,truth,val,models);tc=counts(entries,truth,train,models)
        pooled+=hc.sum(0)
        row={'fold':fold,'selected':config,'inner_candidates':scores,'fitting_indices':train.tolist(),
             'held_out_indices':val.tolist(),'held_out_counts':hc.tolist(),'held_out':hw2.confusion_metrics(*hc.sum(0)),
             'fitting':hw2.confusion_metrics(*tc.sum(0))}
        reports.append(row)
        hw2.write_json(OUT/filename,{'fold_seed':seed,'folds':reports,'out_of_fold':hw2.confusion_metrics(*pooled),
                                    'protocol':'PCA and scalers fit only fitting images, with mirrored copies from those images. Inner three folds select patch weighting and ridge alpha; five outer folds evaluate. Reused development data.',
                                    'official_test_loaded':False})
        print(json.dumps({'fold':fold,'config':config,'held':row['held_out']['f1'],'pooled':hw2.confusion_metrics(*pooled)['f1']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','probe','validate'])
    p.add_argument('--seed',type=int,default=20261006);p.add_argument('--output',default='nested_cv.json');args=p.parse_args()
    if Path(args.output).name!=args.output:p.error('output must be filename')
    with threadpool_limits(limits=4):
        {'prepare':prepare,'probe':probe,'validate':lambda:validate(args.seed,args.output)}[args.command]()
