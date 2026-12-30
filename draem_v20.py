"""Controlled normal-only DRAEM resolution/source factorial on Class8.

Native 256 crops retain the pixels of 512 images; this changes context as well
as scale. Class8 source includes a fixed grayscale appearance intervention.
Neither factor is presented as an isolated causal effect on real defects.
"""
from __future__ import annotations
import argparse, hashlib, time
import draem_v18 as parent
import numpy as np
import torch
import hw2, optimize_hw2 as v2
from sklearn.model_selection import StratifiedKFold, train_test_split

base = parent.base
ROOT = parent.ROOT
OUT = ROOT / 'results/optimization_v20'
ARMS = ['resize_dtd', 'patch_dtd', 'resize_class8', 'patch_class8']
EPOCHS = parent.EPOCHS
SOURCES = ['draem_v20.py', 'scripts/check_round20.py', 'scripts/run_round20.py', 'qa/preflight_draem20.py']
CONFIG = dict(parent.CONFIG, arms=ARMS,
    resolution='256 resize versus 256 native crop from 512; fixed batch8 and full networks',
    native_inference='Nine 256 crops at starts 0,128,256; positive triangular weights normalized per pixel; no upsampling',
    class8_source='Only the 800 gradient-fit normal records; separate local RNG; no held normal source during fitting',
    class8_appearance='Independent normal image; grayscale contrast U(.7,1.3), gamma U(.7,1.3), bias U(-.2,.2), Gaussian noise sigma U(0,.025)',
    target='Frozen round18 perlin_ellipse support and target in 256 coordinates',
    primary='Inner70 chooses non-control arm, checkpoint and raw/ellipse threshold; arm-wise results also reported',
    control='Immutable round18 perlin_ellipse seed42; initial weights, masks and original draw signatures match',
    limitations='Crop changes field of view and effective synthetic-defect size. Class8 arm changes appearance augmentation and chroma along with source. Reused validation and overlapping partitions; no new independent data.')


class InterventionDataset(parent.MatchedDataset):
    def __init__(self, records, arm, seed, length=25600, offset=0, texture_records=None):
        assert arm in ARMS
        super().__init__(records, 'perlin_ellipse', seed, length, offset)
        self.arm20 = arm
        self.texture_records = records if texture_records is None else texture_records
        assert all(not x['defective'] and x['mask'] is None for x in self.texture_records)

    def __getitem__(self, index):
        item = super().__getitem__(index)
        key = item['key']; arm = self.arm20
        gen = torch.Generator().manual_seed(key)
        idx = torch.randint(0, len(self.inner.image_paths), (1,), generator=gen).item()
        dtd = torch.randint(0, len(self.inner.anomaly_source_paths), (1,), generator=gen).item()
        rotate = torch.rand(1, generator=gen).item() > .7
        torch.randint(0, 6, (1,), generator=gen); torch.randint(0, 6, (1,), generator=gen)
        beta = torch.rand(1, generator=gen).item() * .8
        attempt = torch.rand(1, generator=gen).item() <= .5
        assert idx == item['idx'] and dtd == item['dtd']
        rng = np.random.RandomState((key + 901003) % 2**32)
        y, x = rng.randint(0, 257, size=2)
        if arm.startswith('patch'):
            full = parent.cv2.imread(self.inner.image_paths[idx])
            assert full.shape[:2] == (512, 512)
            if rotate:
                self.inner.rot.seed_(key + 1)
                full = self.inner.rot(image=full)
            clean = full[y:y+256, x:x+256].astype(np.float32).transpose(2, 0, 1) / 255.
        else:
            clean = item['image']
        source_index = -1
        if arm.endswith('class8'):
            source_index = int(rng.randint(len(self.texture_records)))
            tex = parent.cv2.imread(str(ROOT / self.texture_records[source_index]['image']))
            if arm.startswith('patch'):
                ty, tx = rng.randint(0, 257, size=2); tex = tex[ty:ty+256, tx:tx+256]
            else:
                tex = parent.cv2.resize(tex, (256, 256))
            gray = tex[:, :, 0].astype(np.float32) / 255.
            contrast, gamma, bias, sigma = rng.uniform(.7, 1.3), rng.uniform(.7, 1.3), rng.uniform(-.2, .2), rng.uniform(0., .025)
            texture = np.clip((gray-gray.mean()) * contrast + gray.mean(), 0., 1.) ** gamma
            texture = np.clip(texture + bias + rng.normal(0., sigma, gray.shape), 0., 1.).astype(np.float32)
            texture = np.repeat(texture[None], 3, axis=0)
        else:
            texture = (item['augmented_image'] - beta * item['image']) / (1.-beta)
        support = item['support'].astype(bool)
        if arm == 'resize_dtd':
            augmented = item['augmented_image']
        else:
            augmented = np.where(support, (1.-beta)*texture + beta*clean, clean).astype(np.float32)
        assert np.isfinite(augmented).all() and augmented.min() >= -2e-7 and augmented.max() <= 1.0000002
        item.update(image=np.ascontiguousarray(clean), augmented_image=np.ascontiguousarray(augmented),
            source_index=source_index, crop=np.array([y, x]), beta=beta, attempt=attempt)
        return item


def directory(arm, seed):
    if arm == 'resize_dtd' and seed == 42:
        return parent.directory('perlin_ellipse', 42)
    return OUT / arm / f'seed{seed}'


def prepare():
    prior = parent.prepare(); path = OUT / 'input_protocol.json'
    if path.exists():
        p = v2.read(path); assert p['config'] == CONFIG
        for n, digest in {**p['source_sha256'], **p['dependency_sha256']}.items():
            assert base.sha(ROOT/n) == digest, n
        for n, digest in p['reference_sha256'].items():
            assert base.sha(parent.OUT/n) == digest, n
        return p
    assert v2.read(parent.OUT/'verification.json')['passed']
    names = ['input_protocol.json', 'verification.json', 'perlin_ellipse/seed42/history.json']
    names += [f'perlin_ellipse/seed42/epoch{e}{s}' for e in EPOCHS for s in ['.pt', '_table.json']]
    p = dict(config=CONFIG, arms=ARMS, adoption=base.ADOPTION,
        source_sha256={n:base.sha(ROOT/n) for n in SOURCES},
        dependency_sha256={**prior['dependency_sha256'], **prior['source_sha256'],
            'scripts/check_round17.py':base.sha(ROOT/'scripts/check_round17.py'),
            'scripts/check_round18.py':base.sha(ROOT/'scripts/check_round18.py')},
        reference_sha256={n:base.sha(parent.OUT/n) for n in names},
        original_ae_sha256=prior['original_ae_sha256'], prior_unet_sha256=prior['prior_unet_sha256'],
        baseline_sha256=prior['baseline_sha256'], source_cache_sha256=prior['source_cache_sha256'],
        training_images=prior['training_images'], validation_images=prior['validation_images'],
        official_source_manifest=prior['official_source_manifest'], dtd_manifest_sha256=prior['dtd_manifest_sha256'],
        budget=dict(epochs=100, updates_per_new_arm=3200, draws_per_arm=25600, checkpoint_epochs=EPOCHS),
        official_test_loaded=False, real_defect_gradient_training=False,
        replication='Only if inner-selected seed42 clears all frozen AE gain/CI/gap/normal-FP gates, repeat all four arms seed123.',
        limitations=CONFIG['limitations'])
    OUT.mkdir(parents=True, exist_ok=True); hw2.write_json(path, p); return p


def tile_weight():
    a = 1.-np.abs((np.arange(256, dtype=np.float32)-127.5)/128.)
    return a[:, None]*a[None, :]


@torch.inference_mode()
def probabilities(r, s, records, arm):
    if arm.startswith('resize'):
        return base.probabilities(r, s, records)
    r.eval(); s.eval(); probs=[]; errors=[]; weight=tile_weight()
    for record in records:
        full = parent.cv2.imread(str(ROOT/record['image'])).astype(np.float32)/255.
        locations = [(y,x) for y in (0,128,256) for x in (0,128,256)]
        acc=np.zeros((512,512),np.float32); den=np.zeros_like(acc); err=np.zeros_like(acc)
        for start in range(0,9,8):
            loc=locations[start:start+8]
            x=torch.from_numpy(np.stack([full[y:y+256,x:x+256].transpose(2,0,1) for y,x in loc])).cuda()
            rec=r(x); p=s(torch.cat([rec,x],1)).softmax(1)[:,1].cpu().numpy()
            mse=(rec-x).square().mean(1).cpu().numpy()
            for (y,x),value,error in zip(loc,p,mse):
                acc[y:y+256,x:x+256]+=value*weight; den[y:y+256,x:x+256]+=weight; err[y:y+256,x:x+256]+=error*weight
        assert np.all(den>0)
        probs.append(acc/den); errors.append(float((err/den).mean()))
    return np.stack(probs), np.asarray(errors,np.float64)


@torch.inference_mode()
def normal_mse(r, records, arm):
    if arm.startswith('resize'):
        return parent.normal_mse(r, records)
    r.eval(); values=[]; weight=tile_weight()
    for record in records:
        full=parent.cv2.imread(str(ROOT/record['image'])).astype(np.float32)/255.
        acc=np.zeros((512,512),np.float32); den=np.zeros_like(acc)
        locations=[(y,x) for y in (0,128,256) for x in (0,128,256)]
        for start in range(0,9,8):
            loc=locations[start:start+8]
            x=torch.from_numpy(np.stack([full[y:y+256,x:x+256].transpose(2,0,1) for y,x in loc])).cuda()
            mse=(r(x)-x).square().mean(1).cpu().numpy()
            for (y,x),e in zip(loc,mse):
                acc[y:y+256,x:x+256]+=e*weight;den[y:y+256,x:x+256]+=weight
        values.append(float((acc/den).mean()))
    return np.asarray(values,np.float64)


@torch.inference_mode()
def synthetic_diagnosis(r,s,seed,arm,splits):
    r.eval();s.eval();rows=[]
    for name,records in [('train_normal',splits['train_normal']),('held_normal',splits['validation_normal'])]:
        dataset=InterventionDataset(records,arm,seed,length=64,offset=1000000,texture_records=splits['train_normal'])
        counts=np.zeros(4,np.int64);mse=[];digest=hashlib.sha256()
        for start in range(0,64,8):
            batch=[dataset[i] for i in range(start,start+8)]
            x=torch.from_numpy(np.stack([b['augmented_image'] for b in batch])).cuda()
            clean=torch.from_numpy(np.stack([b['image'] for b in batch])).cuda()
            rec=r(x);prob=s(torch.cat([rec,x],1)).softmax(1)[:,1].cpu().numpy()
            for p,b in zip(prob,batch):
                target=b['anomaly_mask'][0].astype(bool);counts+=v2.direct_metrics(p>=.5,target);digest.update(target.tobytes())
            mse.extend((rec-clean).square().mean((1,2,3)).cpu().numpy())
        rows.append(dict(group=name,metrics=hw2.confusion_metrics(*counts),reconstruction_mse=float(np.mean(mse)),samples=64,mask_sha256=digest.hexdigest()))
    assert rows[0]['mask_sha256']==rows[1]['mask_sha256']
    return dict(epoch=100,threshold=.5,groups=rows,not_real_homework_f1=True,no_model_selection=True,
        limitation='Only held background images; anomaly sources remain in the fit pool and the simulator is shared.')


def training(arm,seed):
    assert not (arm=='resize_dtd' and seed==42)
    protocol=prepare();dest=directory(arm,seed);dest.mkdir(parents=True,exist_ok=True)
    if (dest/'history.json').exists():return
    assert not (dest/'progress.json').exists(),'No silent restart of interrupted frozen experiment.'
    splits=v2.read(hw2.RESULTS/'splits.json');train=splits['train_normal'];val=splits['validation_normal']+splits['validation_defective']
    truth=np.load(v2.CACHE/'truth.npy',mmap_mode='r');r,s=base.models(seed);initial=base.parameter_digest(r,s)
    reference=v2.read(directory('resize_dtd',seed)/'history.json') if (directory('resize_dtd',seed)/'history.json').exists() else None
    if reference:assert initial==reference['initial_parameters_sha256']
    optimizer=torch.optim.Adam([*r.parameters(),*s.parameters()],lr=.0001)
    scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,[80,90],gamma=.2)
    loader=parent.DataLoader(InterventionDataset(train,arm,seed),batch_size=8,num_workers=4,persistent_workers=True,
        worker_init_fn=base.worker_seed,generator=torch.Generator().manual_seed(seed+987),pin_memory=True)
    ssim=base.SSIM();focal=base.FocalLoss();history=[];common=hashlib.sha256();inputs=hashlib.sha256();targets=hashlib.sha256()
    totals=np.zeros(3);start=time.time()
    for step,batch in enumerate(loader,1):
        assert batch['idx'].min()>=0 and batch['idx'].max()<800
        if arm.endswith('class8'):assert batch['source_index'].min()>=0 and batch['source_index'].max()<800
        common.update(batch['common_signature'].numpy().tobytes());inputs.update(batch['augmented_image'].numpy().tobytes());targets.update(batch['anomaly_mask'].numpy().tobytes())
        clean=batch['image'].cuda(non_blocking=True);aug=batch['augmented_image'].cuda(non_blocking=True);mask=batch['anomaly_mask'].cuda(non_blocking=True)
        r.train();s.train();optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):rec=r(aug);logits=s(torch.cat([rec,aug],1))
        losses=[parent.F.mse_loss(rec.float(),clean),ssim(rec.float(),clean),focal(logits.float().softmax(1),mask)]
        loss=sum(losses);assert torch.isfinite(loss);loss.backward();optimizer.step();totals+=np.array([float(x.detach()) for x in losses])
        if step%32:continue
        epoch=step//32;scheduler.step()
        row=dict(epoch=epoch,losses=(totals/32).tolist(),common_sampling_sha256=common.hexdigest(),input_sha256=inputs.hexdigest(),target_sha256=targets.hexdigest())
        if reference:
            ref=reference['history'][epoch-1]
            assert row['common_sampling_sha256']==ref['common_sampling_sha256'] and row['target_sha256']==ref['target_sha256']
        if epoch%10==0:
            prob,mse=probabilities(r,s,val,arm);table=base.counts_table(prob,truth);checkpoint=dest/f'epoch{epoch}.pt'
            saved=base.state(r,s);saved.update(epoch=epoch,seed=seed,arm=arm,initial_parameters_sha256=initial,config=CONFIG,
                source_sha256=base.sha(__file__),input_protocol_sha256=base.sha(OUT/'input_protocol.json'),training_images=protocol['training_images'],
                common_sampling_sha256=common.hexdigest(),input_sha256=inputs.hexdigest(),target_sha256=targets.hexdigest())
            torch.save(saved,checkpoint);del saved;np.save(dest/f'epoch{epoch}_prob.npy',prob)
            hw2.write_json(dest/f'epoch{epoch}_table.json',dict(epoch=epoch,seed=seed,arm=arm,candidates=table,
                probability_sha256=hashlib.sha256(prob.tobytes()).hexdigest(),normal_validation_mse=mse[:200].tolist(),checkpoint_sha256=base.sha(checkpoint),source_sha256=base.sha(__file__)))
            row['normal_validation_mse']=float(mse[:200].mean());del prob
        history.append(row);totals[:]=0
        hw2.write_json(dest/'progress.json',dict(arm=arm,seed=seed,epochs_finished=epoch,gradient_steps=step,history=history))
        if epoch%5==0:print(dict(arm=arm,seed=seed,epoch=epoch,losses=row['losses'],seconds=round(time.time()-start,1)),flush=True)
    assert step==3200
    fit=normal_mse(r,train,arm);held=normal_mse(r,splits['validation_normal'],arm)
    hw2.write_json(dest/'normal_reconstruction.json',dict(epoch=100,train_mse=fit.tolist(),held_mse=held.tolist(),train_mean=float(fit.mean()),held_mean=float(held.mean()),relative_gap=float(held.mean()/fit.mean()-1)))
    hw2.write_json(dest/'synthetic_diagnosis.json',synthetic_diagnosis(r,s,seed,arm,splits))
    final=base.parameter_digest(r,s);assert final!=initial
    hw2.write_json(dest/'history.json',dict(arm=arm,seed=seed,epochs=100,gradient_steps=3200,initial_parameters_sha256=initial,final_parameters_sha256=final,
        history=history,source_sha256=base.sha(__file__),official_test_loaded=False))
    del r,s,optimizer,loader;torch.cuda.empty_cache()


def tables_for(seed):
    return [dict(v2.read(directory(arm,seed)/f'epoch{e}_table.json'),arm=arm) for arm in ARMS for e in EPOCHS]


def validate(seed):
    tables=tables_for(seed);labels=np.r_[np.zeros(200,int),np.ones(150,int)]
    for fs in base.FOLD_SEEDS:
        pooled={n:np.zeros((350,4),np.int64) for n in ARMS+['inner_selected']};folds=[]
        for fold,(fit,held) in enumerate(StratifiedKFold(5,shuffle=True,random_state=fs).split(np.arange(350),labels)):
            a,b=train_test_split(fit,test_size=.25,random_state=fs+fold,stratify=labels[fit]);selections={}
            for name in pooled:
                choices=[]
                for t in tables:
                    if name=='inner_selected' and t['arm']=='resize_dtd':continue
                    if name!='inner_selected' and t['arm']!=name:continue
                    for row in t['candidates']:
                        c=np.array(row['counts']);choices.append(dict(arm=t['arm'],epoch=t['epoch'],candidate=row['candidate'],f1=hw2.confusion_metrics(*c[b].sum(0))['f1']))
                best=max(choices,key=lambda x:x['f1']);t=next(t for t in tables if t['arm']==best['arm'] and t['epoch']==best['epoch'])
                c=np.array(next(r for r in t['candidates'] if r['candidate']==best['candidate'])['counts'])
                selections[name]=dict(**best,inner_candidate_scores=choices,inner_counts=c[b].tolist(),fitting_counts=c[fit].tolist(),held_out_counts=c[held].tolist(),
                    fitting=hw2.confusion_metrics(*c[fit].sum(0)),held_out=hw2.confusion_metrics(*c[held].sum(0)),checkpoint_sha256=t['checkpoint_sha256'])
                pooled[name][held]=c[held]
            folds.append(dict(fold=fold,fitting_indices=fit.tolist(),held_out_indices=held.tolist(),inner_fitting_indices=a.tolist(),inner_validation_indices=b.tolist(),selections=selections))
        report=dict(training_seed=seed,fold_seed=fs,folds=folds,out_of_fold={n:hw2.confusion_metrics(*c.sum(0)) for n,c in pooled.items()},official_test_loaded=False)
        hw2.write_json(OUT/f'validation_seed{seed}_{fs}.json',report)
        print(dict(seed=seed,fold_seed=fs,f1={n:m['f1'] for n,m in report['out_of_fold'].items()}),flush=True)


def summarize(seed):
    from scripts.check_round7 import paired
    rows=[]
    for fs in base.FOLD_SEEDS:
        report=v2.read(OUT/f'validation_seed{seed}_{fs}.json');prior=v2.read(base.old.prior.OUT/'baseline'/f'validation_{fs}.json');baseline=np.zeros((350,4),np.int64)
        for f in prior['folds']:baseline[f['held_out_indices']]=f['held_out_counts']
        for name in ARMS+['inner_selected']:
            c=np.zeros_like(baseline)
            for f in report['folds']:c[f['held_out_indices']]=f['selections'][name]['held_out_counts']
            metrics=hw2.confusion_metrics(*c.sum(0));bm=hw2.confusion_metrics(*baseline.sum(0))
            rows.append(dict(arm=name,training_seed=seed,fold_seed=fs,held_out=metrics,baseline_f1=bm['f1'],difference=metrics['f1']-bm['f1'],
                paired_baseline_difference_95=paired(baseline,c),maximum_calibration_minus_held=max(f['selections'][name]['fitting']['f1']-f['selections'][name]['held_out']['f1'] for f in report['folds']),
                normal_false_images=int((c[:200,1]>0).sum()),baseline_normal_false_images=int((baseline[:200,1]>0).sum()),
                selections=[{k:f['selections'][name][k] for k in ['arm','epoch','candidate']} for f in report['folds']]))
    return rows


def gate(seed):
    rows=summarize(seed)
    ok=all(x['difference']>.003 and x['paired_baseline_difference_95'][0]>0 and x['maximum_calibration_minus_held']<.10 and x['normal_false_images']<=x['baseline_normal_false_images'] for x in rows if x['arm']=='inner_selected')
    return ok,rows


def run():
    prepare()
    for arm in ARMS[1:]:training(arm,42)
    validate(42);repeat,rows=gate(42)
    hw2.write_json(OUT/'repeat_gate.json',dict(repeat_seed123=repeat,rows=rows,adoption=base.ADOPTION,official_test_loaded=False))
    if repeat:
        for arm in ARMS:training(arm,123)
        validate(123)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','run']);args=p.parse_args()
    base.install_test_guard();torch.set_num_threads(4);parent.cv2.setNumThreads(1)
    prepare() if args.command=='prepare' else run()
