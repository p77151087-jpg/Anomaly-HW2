"""Verify validation evidence and draw measured bottleneck figures."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import json
import hashlib
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import hw2
import optimize_hw2 as v2
import multiscale_hw2 as multi
import bottleneck_hw2 as diag
import signedcurve_hw2 as new


def paired(a,b):
    rng=np.random.default_rng(51)
    differences=[]
    for _ in range(2000):
        idx=rng.integers(len(a),size=len(a))
        differences.append(hw2.confusion_metrics(*b[idx].sum(0))['f1']-hw2.confusion_metrics(*a[idx].sum(0))['f1'])
    return np.quantile(differences,[.025,.975]).tolist()


def main():
    entries,truth=diag.load()
    enriched=v2.read(new.OUT/'validation_components.json')
    records,_,_=v2.split_validation()
    mask_details=[]
    for i,row in enumerate(records):
        native=np.zeros((512,512),bool)
        if row['mask']:
            with Image.open(ROOT/row['mask']) as image:
                pixels=np.asarray(image.convert('L'))
                native=pixels>0
            assert set(np.unique(pixels)).issubset({0,255})
        assert np.array_equal(native,truth[i])
        if row['defective'] and entries[i]['label_geometry']['axes'][0]<2:
            mask_details.append({'index':i,'path':row['mask'],'area':int(native.sum()),
                                 'axes':entries[i]['label_geometry']['axes']})
    comparisons=[]
    stored_predictions={}
    for filename in ('nested_cv.json','nested_repeat.json'):
        old_report=v2.read(multi.OUT/filename)
        new_report=v2.read(new.OUT/filename)
        oldcounts,newcounts=np.zeros((350,4),np.int64),np.zeros((350,4),np.int64)
        seen=[]
        for f,g in zip(old_report['folds'],new_report['folds']):
            assert f['fitting_indices']==g['fitting_indices'] and f['held_out_indices']==g['held_out_indices']
            assert set(f['fitting_indices']).isdisjoint(f['held_out_indices'])
            old_model=multi.fit(entries,f['fitting_indices'],f['selected'])
            new_model=new.fit(enriched,g['fitting_indices'],g['selected'])
            for i in f['held_out_indices']:
                p=multi.predict({'components':entries[i]['components']},old_model,f['selected'])
                q=new.predict({'components':enriched[i]['components']},new_model,g['selected'])
                # Removing/changing labels and identifiers cannot alter prediction.
                changed={**enriched[i],'image':'arbitrary','defective':not enriched[i]['defective'],
                         'label_geometry':{'axes':[-999,999]},'diagnostic_nearest_component':999}
                assert np.array_equal(q,new.predict(changed,new_model,g['selected']))
                oldcounts[i]=v2.direct_metrics(p,truth[i]);newcounts[i]=v2.direct_metrics(q,truth[i]);seen.append(i)
                if filename=='nested_cv.json':stored_predictions[i]=p
        assert sorted(seen)==list(range(350))
        oldf=hw2.confusion_metrics(*oldcounts.sum(0))['f1']
        newf=hw2.confusion_metrics(*newcounts.sum(0))['f1']
        assert abs(oldf-old_report['out_of_fold']['f1'])<1e-12
        assert abs(newf-new_report['out_of_fold']['f1'])<1e-12
        comparisons.append({'seed':new_report['fold_seed'],'round4_f1':oldf,'candidate_f1':newf,
                            'difference':newf-oldf,'paired_bootstrap_95':paired(oldcounts,newcounts)})
        hw2.write_json(diag.OUT/('paired_'+filename),{'old_counts':oldcounts.tolist(),'candidate_counts':newcounts.tolist()})
    result={'passed':True,'native_validation_masks_verified':350,'tiny_width_masks':mask_details,
            'prediction_label_independence_verified':True,'same_outer_splits_verified':True,
            'comparisons':comparisons,'official_test_loaded':False,
            'bootstrap_limitation':'Paired image bootstrap of cross-fitted predictions; does not include dependence between folds or adaptive selection uncertainty.'}
    # Retain the existing model unless both repeated comparisons support improvement.
    result['adopt_candidate']=all(r['paired_bootstrap_95'][0]>0 and r['difference']>.003 for r in comparisons)
    result['decision']='Candidate requires frozen evaluation' if result['adopt_candidate'] else 'Retain round 4; no fifth official Test evaluation'
    files=['bottleneck_hw2.py','signedcurve_hw2.py','scripts/probe_weighting_v5.py','scripts/summarize_bottleneck_v5.py']
    result['source_sha256']={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
    hw2.write_json(diag.OUT/'verification.json',result)

    attribution=v2.read(diag.OUT/'attribution.json')
    learning=v2.read(diag.OUT/'learning_curve.json')
    fig,ax=plt.subplots(1,2,figsize=(11.4,4.0))
    keys=['baseline','oracle_short_axis','oracle_axes','oracle_all_geometry']
    names=['Actual OOF','Oracle width','Oracle axes','Oracle all geometry']
    values=[attribution['cases'][k]['f1'] for k in keys]
    ax[0].barh(names[::-1],values[::-1],color=['#b5bec6']*3+['#326899'])
    ax[0].set_xlim(.82,1.025);ax[0].set_xlabel('Pixel F1\nOracle uses answers; NOT achieved model scores',fontsize=9);ax[0].set_title('Error attribution on Train validation')
    for i,v in enumerate(values[::-1]):ax[0].text(v+.003,i,f'{v:.4f}',va='center',fontsize=9)
    sizes=[30,60,90,120]
    for key,label,color in [('fitting','Fitting','#a47038'),('held_out','Held out','#326899')]:
        y=[[r[key]['f1'] for r in learning['rows'] if r['defects_per_fitting_fold']==n] for n in sizes]
        ax[1].plot(sizes,np.mean(y,1),'o-',color=color,label=label)
        ax[1].fill_between(sizes,np.min(y,1),np.max(y,1),color=color,alpha=.13)
    ax[1].set_xticks(sizes);ax[1].set_ylim(.83,.96);ax[1].legend(loc='lower right')
    ax[1].set_xlabel('Defect images per fitting fold');ax[1].set_ylabel('Pixel F1')
    ax[1].set_title('More data helps; fixed model and held-out folds')
    fig.tight_layout();fig.savefig(hw2.RESULTS/'figures/bottleneck_v5.png',dpi=170,bbox_inches='tight');plt.close(fig)

    # Six largest pixel-error validation cases; explicitly selected for diagnosis.
    images=np.load(v2.CACHE/'images.npy',mmap_mode='r')
    fig,axes=plt.subplots(2,3,figsize=(10.2,6.8))
    for ax,row in zip(axes.flat,attribution['largest_errors'][:6]):
        i=row['index'];center=entries[i]['label_geometry']['center'];radius=int(np.ceil(max(75,*row['label_axes'],*row['predicted_axes'])))+10
        lo=np.maximum(np.asarray(center,dtype=int)-radius,0);hi=np.minimum(lo+2*radius,512)
        region=np.s_[lo[0]:hi[0],lo[1]:hi[1]]
        ax.imshow(images[i][region],cmap='gray',vmin=0,vmax=1)
        ax.contour(truth[i][region],levels=[.5],colors=['#00d881'],linewidths=1.1)
        ax.contour(stored_predictions[i][region],levels=[.5],colors=['#ff5b4d'],linewidths=1.1)
        ax.set_title(f"Train val {i} | OOF F1 {row['f1']:.3f}\nGT half-width {row['label_axes'][0]:.1f} | predicted {row['predicted_axes'][0]:.1f}",fontsize=10)
        ax.axis('off')
    fig.suptitle('Largest validation pixel errors: green = weak label; red = prediction',fontsize=11)
    fig.tight_layout();fig.savefig(hw2.RESULTS/'figures/bottleneck_examples_v5.png',dpi=150);plt.close(fig)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
