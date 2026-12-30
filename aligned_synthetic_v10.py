"""Fit-only input-feature matching for the immutable synthetic crack bank.

Changes the generator's sampling distribution by rejection and resampling.
Images, proxy-target construction, network, epochs and draw budget match round 9.
No real held-out input or annotation determines a sampling weight.
"""
from __future__ import annotations
import argparse
import json
import time
import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits
import hw2
import optimize_hw2 as v2
import multiscale_hw2 as multi
import bottleneck_hw2 as diag
import round4_hw2 as v4
import roi_hw2 as roi
import synthetic_v8 as precise
import weak_synthetic_v9 as weak

OUT=hw2.RESULTS/'optimization_v10'
PRETRAIN=dict(precise.PRETRAIN)
ALIGNMENT=dict(neighbors=5,real_loo_cutoff_quantile=.95,draws='same positive and normal counts as round 9',
               evaluation_draw_seed=818)


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    prior=v2.read(weak.OUT/'input_protocol.json')
    metadata=v2.read(weak.OUT/'synthetic_geometry.json')
    assert prior['verified_identical_crops']==len(metadata) and not prior['official_test_loaded']
    assert prior['round8_patch_sha256']==precise.sha(precise.CACHE/'patches.npy')
    assert prior['geometry_sha256']==precise.sha(weak.OUT/'synthetic_geometry.json')
    hw2.write_json(OUT/'input_protocol.json',{
        'source_sha256':precise.sha(__file__),'round9_input_protocol_sha256':precise.sha(weak.OUT/'input_protocol.json'),
        'bank_patch_sha256':precise.sha(precise.CACHE/'patches.npy'),
        'bank_geometry_sha256':precise.sha(weak.OUT/'synthetic_geometry.json'),
        'bank_crops':len(metadata),'alignment_config':ALIGNMENT,'pretrain_config':PRETRAIN,
        'official_test_loaded':False,
        'rule':'Use only the permitted real fitting components that fit the fixed geometry teacher. Standardize their eight input features. In each synthetic background group, reject candidates outside the fitting real leave-one-out nearest-distance 95th percentile. Each supported real prototype assigns equal probability to up to five nearest remaining synthetic positives. Sample the original positive draw count with replacement each epoch; use every original normal crop once. Fixed evaluation draws use seed 818. Unsupported real prototypes are disclosed, not matched beyond the cutoff.',
        'adoption_rule':'Both real image splits: exceed fixed BASE by >0.003, paired bootstrap lower bound >0, maximum fold fitting-minus-held F1 <0.10; also exceed the matched round-nine variant with paired lower bound >0. Each used pretraining stage must have synthetic fitting-minus-held F1 <0.10.',
        'limitations':'Adaptive reuse of the real validation images. The bank is finite; sampling cannot add missing features. Fewer unique synthetic positives can increase overfitting. Proxy ellipses inherit the existing supervised teacher bias. Synthetic background holdout was used by the existing AEs.'})
    print(json.dumps({'prepared_bank':len(metadata),'alignment':ALIGNMENT}),flush=True)


def sampling_rule(metadata,models):
    """Prototype matching depends only on fitting-teacher input rows."""
    spec=v4.export(models[0],'regression')
    reference=np.asarray(spec['kernel_x'],np.float64)
    loo=np.linalg.norm(reference[:,None,:]-reference[None,:,:],axis=2)
    np.fill_diagonal(loo,np.inf)
    cutoff=float(np.quantile(loo.min(1),ALIGNMENT['real_loo_cutoff_quantile']))
    features=np.asarray([multi.inputs(m['component'],diag.BASE['form']) for m in metadata])
    standardized=(features-np.asarray(spec['mean']))/np.asarray(spec['scale'])
    groups={}
    for held,label in [(False,'fitting'),(True,'validation')]:
        positives=np.array([i for i,m in enumerate(metadata) if not m['normal'] and m['synthetic_validation']==held])
        negatives=[i for i,m in enumerate(metadata) if m['normal'] and m['synthetic_validation']==held]
        distances=np.linalg.norm(reference[:,None,:]-standardized[None,positives,:],axis=2)
        weights=np.zeros(len(positives),np.float64);supported=0
        for d in distances:
            candidates=np.flatnonzero(d<=cutoff)
            selected=candidates[np.argsort(d[candidates],kind='stable')[:ALIGNMENT['neighbors']]]
            if len(selected):weights[selected]+=1/len(selected);supported+=1
        assert supported and weights.sum()>0
        weights/=weights.sum()
        nearest=distances.min(0)
        source=features[positives]
        groups[label]={
            'positive_indices':positives.tolist(),'normal_indices':negatives,'positive_probabilities':weights.tolist(),
            'positive_draw_count':len(positives),'supported_real_prototypes':supported,'real_prototypes':len(reference),
            'unique_supported_synthetic_positives':int(np.count_nonzero(weights)),
            'effective_positive_sample_size':float(1/np.square(weights).sum()),
            'original_fraction_above_cutoff':float(np.mean(nearest>cutoff)),
            'weighted_fraction_above_cutoff':float(weights[nearest>cutoff].sum()),
            'original_median_component_half_length_px':float(np.median(1/source[:,-1])),
            'original_median_signed_quadratic_over_length':float(np.median(source[:,5])),
        }
    result={'config':ALIGNMENT,'real_loo_distance_95':cutoff,'groups':groups}
    rng=np.random.default_rng(ALIGNMENT['evaluation_draw_seed'])
    for group in groups.values():
        draws=draw(group,rng)
        positive=[i for i in draws if not metadata[i]['normal']]
        group['evaluation_indices']=draws.tolist()
        group['evaluation_unique_backgrounds']=len({metadata[i]['background_index'] for i in draws})
        group['evaluation_median_component_half_length_px']=float(np.median(1/features[positive,-1]))
        group['evaluation_median_signed_quadratic_over_length']=float(np.median(features[positive,5]))
    return result


def draw(group,rng):
    positives=rng.choice(group['positive_indices'],size=group['positive_draw_count'],replace=True,p=group['positive_probabilities'])
    return rng.permutation(np.r_[positives,np.array(group['normal_indices'],dtype=int)])


def pretrain(entries,indices,directory,stage):
    directory.mkdir(parents=True,exist_ok=True)
    checkpoint=directory/f'{stage}_encoder.pt';summary=directory/f'{stage}_pretraining.json'
    expected=sorted(map(int,indices))
    if summary.exists():
        report=v2.read(summary)
        assert report['real_fitting_indices']==expected and report['source_sha256']==precise.sha(__file__)
        assert report['checkpoint_sha256']==precise.sha(checkpoint)
        assert report['selection_sha256']==precise.sha(directory/f'{stage}_selection.json')
        return checkpoint
    models=weak.policy(entries,indices)
    metadata=v2.read(weak.OUT/'synthetic_geometry.json')
    y,_=weak.targets(metadata,models);x=np.load(precise.CACHE/'patches.npy',mmap_mode='r')
    selection=sampling_rule(metadata,models)
    spec=[v4.export(m,'classifier' if i==1 else 'regression') for i,m in enumerate(models)]
    hw2.write_json(directory/f'{stage}_rule.json',{'real_fitting_indices':expected,'config':diag.BASE,'models':spec})
    hw2.write_json(directory/f'{stage}_selection.json',selection)
    fitting=np.array(selection['groups']['fitting']['evaluation_indices'])
    held=np.array(selection['groups']['validation']['evaluation_indices'])
    assert {metadata[i]['background_index'] for i in fitting}.isdisjoint({metadata[i]['background_index'] for i in held})
    hw2.seed_everything(PRETRAIN['seed']);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=precise.Segmenter().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=PRETRAIN['learning_rate'],weight_decay=PRETRAIN['weight_decay'])
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,PRETRAIN['epochs'],eta_min=5e-5)
    rng=np.random.default_rng(PRETRAIN['seed']);best=-1.;best_epoch=0;stale=0;history=[]
    print(json.dumps({'alignment':directory.name+'/'+stage,'unique_positive':selection['groups']['fitting']['unique_supported_synthetic_positives'],
        'effective_samples':selection['groups']['fitting']['effective_positive_sample_size']}),flush=True)
    for epoch in range(1,PRETRAIN['epochs']+1):
        model.train();order=draw(selection['groups']['fitting'],rng);total=0.;started=time.time()
        for start in range(0,len(order),PRETRAIN['batch_size']):
            current=order[start:start+PRETRAIN['batch_size']]
            a=torch.tensor(x[current],device=device);b=torch.tensor(y[current],device=device)
            a,b=roi.augment(a,b);objective=precise.loss(model(a),b)
            optimizer.zero_grad(set_to_none=True);objective.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            total+=float(objective.detach())*len(current)
        scheduler.step();val=weak.metrics(model,x,y,held,device)
        history.append({'epoch':epoch,'fitting_objective':total/len(order),'validation':val,'seconds':time.time()-started})
        if val['proxy_synthetic_pixel_f1']>best:
            best=val['proxy_synthetic_pixel_f1'];best_epoch=epoch;stale=0
            torch.save({'encoder_state':model.encoder.state_dict(),'segmenter_state':model.state_dict(),
                'epoch':epoch,'config':PRETRAIN,'real_fitting_indices':expected},checkpoint)
        else:stale+=1
        if epoch%10==0:print(json.dumps({'pretraining':directory.name+'/'+stage,'epoch':epoch,'proxy_f1':val['proxy_synthetic_pixel_f1']}),flush=True)
        if stale>=PRETRAIN['patience']:break
    state=torch.load(checkpoint,map_location=device,weights_only=True);model.load_state_dict(state['segmenter_state'])
    report={'real_fitting_indices':expected,'stage':stage,'config':PRETRAIN,'best_epoch':best_epoch,
        'fitting':weak.metrics(model,x,y,fitting,device),'validation':weak.metrics(model,x,y,held,device),
        'history':history,'source_sha256':precise.sha(__file__),'checkpoint_sha256':precise.sha(checkpoint),
        'rule_sha256':precise.sha(directory/f'{stage}_rule.json'),'selection_sha256':precise.sha(directory/f'{stage}_selection.json'),
        'bank_geometry_sha256':precise.sha(weak.OUT/'synthetic_geometry.json'),
        'official_test_loaded':False,'interpretation':'F1 measures resampled proxy synthetic ellipses, not official DAGM performance and not comparable to the unweighted round-nine corpus.'}
    hw2.write_json(summary,report)
    del model;torch.cuda.empty_cache()
    return checkpoint


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['prepare'])
    args=parser.parse_args()
    with threadpool_limits(limits=4):prepare()
