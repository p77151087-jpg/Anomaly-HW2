"""Restore all joint checkpoints, nested choices and original-pixel counts."""
from pathlib import Path
import sys,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import draem_v17 as new
import numpy as np,torch
import hw2,optimize_hw2 as v2,unet_v14 as old
from scripts.check_round7 import paired
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def independent_mask(prob,c):
    if c['variant']=='draem_raw':return prob>=c['threshold']
    # Independent dense ellipse rasterization after inherited candidate cleanup.
    from scipy.ndimage import label
    mask=old.postprocess(prob,c['threshold']);result=np.zeros_like(mask)
    if not mask.any():return result
    labels,n=label(mask);mass=np.bincount(labels.ravel(),weights=prob.ravel(),minlength=n+1);mass[0]=-1
    yy,xx=np.nonzero(labels==np.argmax(mass));x=xx.astype(float);y=yy.astype(float)
    cx=x.mean();cy=y.mean();d=np.stack([x-cx,y-cy]);cov=d@d.T/len(x)
    vals,vec=np.linalg.eigh(cov);a,b=np.maximum(2*np.sqrt(np.maximum(vals[::-1],0)),.75)
    u,v=vec[:,-1];Y,X=np.ogrid[:512,:512];dx=X-cx;dy=Y-cy
    result=((dx*u+dy*v)/a)**2+((-dx*v+dy*u)/b)**2<=1
    result[:8]=False;result[-8:]=False;result[:,:8]=False;result[:,-8:]=False
    return result

def main():
    new.install_test_guard();protocol=new.prepare();seeds=[42]
    gate=v2.read(new.OUT/'repeat_gate.json')
    if gate['repeat_seed123']:seeds.append(123)
    splits=v2.read(hw2.RESULTS/'splits.json');records=splits['validation_normal']+splits['validation_defective']
    truth=np.load(v2.CACHE/'truth.npy',mmap_mode='r');summaries=[];checkpoint_hashes={};restored=0;candidate_records=0;allcounts={};examples={}
    for name,d in protocol['original_ae_sha256'].items():assert new.sha(hw2.RESULTS/name)==d
    for name,d in protocol['prior_unet_sha256'].items():assert new.sha(hw2.RESULTS/name)==d
    for name,d in protocol['dependency_sha256'].items():assert new.sha(ROOT/name)==d
    for seed in seeds:
        directory=new.OUT/f'seed{seed}';tables=[]
        history=v2.read(directory/'history.json');assert history['epochs']==100 and history['gradient_steps']==3200
        assert history['source_sha256']==new.sha(ROOT/'draem_v17.py')
        assert history['initial_parameters_sha256']!=history['final_parameters_sha256']
        for epoch in range(10,101,10):
            path=directory/f'epoch{epoch}.pt';checkpoint=torch.load(path,map_location='cpu',weights_only=False)
            assert checkpoint['source_sha256']==new.sha(ROOT/'draem_v17.py')
            assert checkpoint['input_protocol_sha256']==new.sha(new.OUT/'input_protocol.json')
            assert checkpoint['training_images']==protocol['training_images']
            assert set(checkpoint['training_images']).isdisjoint(protocol['validation_images'])
            assert checkpoint['epoch']==epoch and checkpoint['seed']==seed
            r,s=new.models(seed);r.load_state_dict(checkpoint['reconstruction']);s.load_state_dict(checkpoint['segmentation']);del checkpoint
            prob,mse=new.probabilities(r,s,records);saved=v2.read(directory/f'epoch{epoch}_table.json')
            assert saved['probability_sha256']==hashlib.sha256(prob.tobytes()).hexdigest()
            assert np.array_equal(mse[:200],saved['normal_validation_mse'])
            rebuilt=[]
            for row in saved['candidates']:
                counts=np.array([v2.direct_metrics(independent_mask(p,row['candidate']),truth[i]) for i,p in enumerate(prob)])
                assert np.array_equal(counts,row['counts']),(seed,epoch,row['candidate'])
                rebuilt.append(dict(candidate=row['candidate'],counts=counts.tolist()));restored+=350;candidate_records+=1
            assert [x['candidate'] for x in rebuilt]==new.candidate_list('draem_inner_selected')
            assert new.sha(path)==saved['checkpoint_sha256'];checkpoint_hashes[path.relative_to(new.OUT).as_posix()]=new.sha(path)
            tables.append(saved)
            for i in new.EXAMPLES:examples[seed,epoch,i]=prob[i]
            del r,s,prob;torch.cuda.empty_cache()
            print(dict(restored_seed=seed,epoch=epoch,candidate_predictions=restored),flush=True)
        for fold_seed in new.FOLD_SEEDS:
            report=v2.read(directory/f'validation_{fold_seed}.json');base=v2.read(old.prior.OUT/'baseline'/f'validation_{fold_seed}.json')
            baseline=np.zeros((350,4),np.int64)
            for f in base['folds']:baseline[f['held_out_indices']]=f['held_out_counts']
            lookup={n:np.zeros_like(baseline) for n in new.VARIANTS};seen=[]
            for f in report['folds']:
                fit,held=set(f['fitting_indices']),set(f['held_out_indices']);a,b=set(f['inner_fitting_indices']),set(f['inner_validation_indices'])
                assert len(fit)==280 and len(held)==70 and fit.isdisjoint(held) and a.isdisjoint(b) and a|b==fit
                seen.extend(held)
                for variant in new.VARIANTS:
                    selected=f['selections'][variant];scores=[]
                    for table in tables:
                        for row in table['candidates']:
                            if variant!='draem_inner_selected' and row['candidate']['variant']!=variant:continue
                            c=np.array(row['counts']);score=hw2.confusion_metrics(*c[f['inner_validation_indices']].sum(0))['f1']
                            scores.append(dict(epoch=table['epoch'],candidate=row['candidate'],f1=score))
                    assert scores==selected['inner_candidate_scores']
                    chosen=max(scores,key=lambda x:x['f1']);assert chosen['epoch']==selected['epoch'] and chosen['candidate']==selected['candidate'] and chosen['f1']==selected['inner_f1']
                    table=next(t for t in tables if t['epoch']==chosen['epoch']);row=next(r for r in table['candidates'] if r['candidate']==chosen['candidate']);c=np.array(row['counts'])
                    assert np.array_equal(c[f['fitting_indices']],selected['fitting_counts']) and np.array_equal(c[f['held_out_indices']],selected['held_out_counts'])
                    lookup[variant][f['held_out_indices']]=c[f['held_out_indices']]
            assert sorted(seen)==list(range(350))
            for variant,c in lookup.items():
                m=hw2.confusion_metrics(*c.sum(0));assert m==report['out_of_fold'][variant]
                fitm=hw2.confusion_metrics(*np.sum([np.sum(f['selections'][variant]['fitting_counts'],0) for f in report['folds']],0))
                gap=max(f['selections'][variant]['fitting']['f1']-f['selections'][variant]['held_out']['f1'] for f in report['folds'])
                bm=hw2.confusion_metrics(*baseline.sum(0));ci=paired(baseline,c)
                row=dict(variant=variant,training_seed=seed,fold_seed=fold_seed,held_out=m,pooled_calibration=fitm,
                    maximum_calibration_minus_held=gap,baseline_f1=bm['f1'],difference=m['f1']-bm['f1'],paired_baseline_difference_95=ci,
                    normal_false_images=int((c[:200,1]>0).sum()),baseline_normal_false_images=int((baseline[:200,1]>0).sum()),
                    selected_epochs=[f['selections'][variant]['epoch'] for f in report['folds']],
                    selected_rules=[f['selections'][variant]['candidate'] for f in report['folds']])
                summaries.append(row);allcounts[seed,fold_seed,variant]=c
                print(dict(verified=variant,seed=seed,fold_seed=fold_seed,f1=m['f1'],gain=row['difference']),flush=True)
    primary=[r for r in summaries if r['variant']=='draem_inner_selected']
    adopt=len(seeds)==2 and all(r['difference']>.003 and r['paired_baseline_difference_95'][0]>0 and r['maximum_calibration_minus_held']<.10 and r['normal_false_images']<=r['baseline_normal_false_images'] for r in primary)
    normal=[dict(training_seed=s,**v2.read(new.OUT/f'seed{s}/normal_reconstruction.json')) for s in seeds]
    result=dict(passed=True,adopt_candidate=adopt,primary_variant='draem_inner_selected',experiments=summaries,
        complete_joint_training=True,official_full_width_networks=True,neural_initializations=seeds,neural_seed_replication_performed=len(seeds)==2,
        checkpoint_count=len(checkpoint_hashes),candidate_predictions_restored=restored,candidate_tables_verified=candidate_records,
        checkpoint_sha256=checkpoint_hashes,source_sha256={n:new.sha(ROOT/n) for n in new.SOURCES},
        input_protocol_sha256=new.sha(new.OUT/'input_protocol.json'),normal_reconstruction=normal,repeat_gate=gate,
        preflight=v2.read(ROOT/'qa/round17_preflight.json'),fixed_ae_and_prior_unet_hashes_unchanged=True,
        official_test_loaded=False,official_test_evaluation_rounds=4,
        limitations='100 epochs/3200 joint steps, not original example 700 epochs; full method and full widths, but modern BF16 training and resized scoring. Real masks only calibrate; calibration gap is not gradient-training F1. Normal MSE gap and synthetic diagnostics cannot prove no overfitting. Validation pool has been reused in prior rounds. Shared normal-only trajectory and overlapping calibration folds introduce dependence; paired bootstrap does not cover adaptive selection. Weak ellipses do not trace actual crack boundaries. No new Test evaluation.')
    hw2.write_json(new.OUT/'verification.json',result)
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.5))
    for ax,fs in zip(axes,new.FOLD_SEEDS):
        rows=[r for r in summaries if r['fold_seed']==fs and r['training_seed']==42]
        ax.bar(['DRAEM raw','DRAEM ellipse','Inner selected'],[r['held_out']['f1'] for r in rows],color=['#608ca5','#caa265','#3c7d69'])
        ax.axhline(rows[0]['baseline_f1'],color='black',ls='--',label='Frozen AE + geometry')
        ax.set_ylim(0,1);ax.set_ylabel('Held-out pixel F1');ax.set_title(f'Fold split {fs}');ax.legend(fontsize=9)
        for i,r in enumerate(rows):ax.text(i,r['held_out']['f1']+.025,f"{r['held_out']['f1']:.4f}",ha='center')
    fig.tight_layout();fig.savefig(hw2.RESULTS/'figures/round17_draem.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.3))
    history=v2.read(new.OUT/'seed42/history.json')['history'];epochs=[r['epoch'] for r in history]
    for j,name in enumerate(['MSE','SSIM loss','Focal loss']):axes[0].plot(epochs,[r['losses'][j] for r in history],label=name)
    axes[0].set_xlabel('Epoch');axes[0].set_ylabel('Normal/synthetic training objective');axes[0].legend()
    for variant in ['draem_raw','draem_ellipse']:
        maxima=[]
        for e in range(10,101,10):
            t=v2.read(new.OUT/'seed42'/f'epoch{e}_table.json');maxima.append(max(hw2.confusion_metrics(*np.array(r['counts'])[200:].sum(0))['f1'] for r in t['candidates'] if r['candidate']['variant']==variant))
        axes[1].plot(range(10,101,10),maxima,'o-',label=variant)
    axes[1].set_ylim(0,1);axes[1].set_xlabel('Epoch');axes[1].set_ylabel('Diagnostic real-defect F1');axes[1].set_title('All-defect threshold oracle: not validation score');axes[1].legend()
    fig.tight_layout();fig.savefig(hw2.RESULTS/'figures/round17_learning.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(5,4,figsize=(10,12))
    images=np.load(v2.CACHE/'images.npy',mmap_mode='r');report=v2.read(new.OUT/'seed42'/f'validation_{new.FOLD_SEEDS[0]}.json')
    for j,i in enumerate(new.EXAMPLES):
        fold=next(f for f in report['folds'] if i in f['held_out_indices']);sel=fold['selections']['draem_inner_selected'];p=examples[42,sel['epoch'],i]
        for k,a in enumerate([images[i],truth[i],p,independent_mask(p,sel['candidate'])]):
            axes[j,k].imshow(a,cmap='gray' if k!=2 else 'magma',vmin=0,vmax=1);axes[j,k].axis('off')
        axes[j,0].set_title(f'Fixed held image {i}')
    for k,name in enumerate(['Original','Weak ellipse','DRAEM probability','Inner-selected mask']):axes[0,k].set_title(name)
    fig.tight_layout();fig.savefig(hw2.RESULTS/'figures/round17_examples.png',dpi=160);plt.close(fig)
    print(json.dumps(dict(passed=True,adopt_candidate=adopt,checkpoint_count=len(checkpoint_hashes))),flush=True)
if __name__=='__main__':
    torch.set_num_threads(4);main()
