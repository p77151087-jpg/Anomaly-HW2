"""Create a separately frozen gradient reconstruction experiment."""
from pathlib import Path
r=Path(__file__).resolve().parents[1]
s=(r/'contractive_v30.py').read_text(encoding='utf-8')
s=s.replace('optimization_v30','optimization_v32').replace('contractive_v30','gradient_v32').replace('Round30','Round32').replace('INNER=3020;INNER_REPLICATION=23020','INNER=3220;INNER_REPLICATION=23220')
start=s.index('ARMS=');end=s.index('sha=base.sha',start)
s=s[:start]+'''RETAINED=hw2.RESULTS/'optimization_v30';RETAINED_CACHE=ROOT/'.cache/contractive_v30'
ARMS=[dict(index=0,name='fp32_mse',reference_fraction=0.),dict(index=1,name='gradient_weak',reference_fraction=.05),dict(index=2,name='gradient_strong',reference_fraction=.2)]
SOURCES=['gradient_v32.py','qa/preflight_gradient32.py','scripts/check_round32.py','scripts/run_round32.py']
DEPS=base.DEPS+['ssim_v24.py','fourier_v25.py','scripts/check_round25.py','qa/preflight_fourier25.py']
SETTINGS=dict(architecture='Retained Compact AE p0,518129parameters,no dropout/BatchNorm or skips',
    training='800normal Train images,512x512,Adam.001,batch4,FP32 without TF32,20fixedepochs; matched initialization and minibatch order. Two retained Round30 FP32MSE controls,4new trainings.',
    objective='MSE + lambda * average over scales1,2,4 of mean((Sobel_x(avgpool_s(prediction-input)))^2+(Sobel_y(avgpool_s(prediction-input)))^2)/2. Sobel kernels normalized /8; reflect padding1 after nonoverlapping average pooling.',
    coefficient='lambda=fraction*(reference_MSE/reference_gradient_loss); fractions0,.05,.2,normal-only reference retained Round30 seed42 FP32MSE checkpoint,first32 fitting normals. Same fixed coefficients across seeds.',
    scoring='Unchanged signed AE residual replaces compact member of original3AE RMS3 agreement. No new scale or scoreblend; threshold.06,border8,closing3,area12,elongation1.5 and geometry policy fixed.',
    diagnostics='Epoch first32 train/held clean MSE. Final all800/200 clean MSE and mean multiscale Sobel loss. No validation-loss or F1 checkpoint selection.',
    interpretation='Signed Sobel gradient matching at3scales,not original absolute-gradient GDL or a published DAGM result. Better normal edges can still reduce defect contrast; F1 must be measured.')
GATES=dict(base.GATES)
''' +s[end:]
s=s.replace('def directory(arm,seed):return OUT/f"{ARMS[arm][\'name\']}_seed{seed}"','def directory(arm,seed):return (RETAINED if arm==0 else OUT)/f"{ARMS[arm][\'name\']}_seed{seed}"')
s=s.replace('def cache_dir(arm,seed):return CACHE/directory(arm,seed).name','def cache_dir(arm,seed):return (RETAINED_CACHE if arm==0 else CACHE)/directory(arm,seed).name')
start=s.index('def probe_like');end=s.index('def calibration',start)
s=s[:start]+'''def gradient_loss(prediction,target):
    error=prediction-target;terms=[]
    kernel=error.new_tensor([[-1.,0.,1.],[-2.,0.,2.],[-1.,0.,1.]])/8
    kernels=torch.stack([kernel,kernel.T])[:,None]
    for scale in (1,2,4):
        e=error if scale==1 else F.avg_pool2d(error,scale,scale)
        grad=F.conv2d(F.pad(e,(1,1,1,1),mode='reflect'),kernels)
        terms.append(grad.square().mean())
    return torch.stack(terms).mean()


@torch.inference_mode()
def reference_diagnostics(model,images):
    model.eval();device=next(model.parameters()).device;values=[]
    for start in range(0,len(images),BATCH):
        x=torch.from_numpy(np.array(images[start:start+BATCH])).to(device);pred=model(x)
        values.append([float((pred-x).square().mean()),float(gradient_loss(pred,x))])
    return dict(mse=float(np.mean(values,axis=0)[0]),gradient_loss=float(np.mean(values,axis=0)[1]),images=len(images))


''' +s[end:]
s=s.replace("old=controls.OUT/controls.name(0.,42)/'last.pt'","old=directory(0,42)/'last.pt'")
s=s.replace("result['jacobian_per_latent']","result['gradient_loss']")
s=s.replace('optimization_v29','optimization_v31')
start=s.index('    # Verify retained');end=s.index('    c=calibration()',start)
s=s[:start]+'''    inputs=[hw2.RESULTS/'splits.json',base.v4.OUT/'frozen_selection.json',hw2.RESULTS/'optimization_v31/verification.json',hw2.RESULTS/'optimization_v31/input_protocol.json',
        ORIGINAL/'validation_components.json',*[ORIGINAL/f'validation_{fs}.json' for fs in FOLDS],
        *[v2.CACHE/n for n in ['images.npy','truth.npy','denoise_seed42.npy','denoise_seed123.npy']]]
    inputs += [hw2.RESULTS/n for n in frozen['checkpoint_sha256']]+[ROOT/record['image'] for record in training]
    retained=v2.read(RETAINED/'verification.json');assert retained['passed']
    inputs += [RETAINED/'verification.json',RETAINED/'input_protocol.json']
    for seed in SEEDS:
        d=directory(0,seed);result=v2.read(d/'training_result.json');assert result['checkpoint_sha256']==sha(d/'last.pt')
        inputs += [d/'last.pt',d/'training_result.json',d/'history.json',d/'residual_cache.json',cache_dir(0,seed)/'signed.npy']
''' +s[end:]
s=s.replace('FP32MSE/weak/strong','retained FP32MSE/weak-gradient/strong-gradient').replace('inner23020','inner23220')
start=s.index('        adaptation=');end=s.index('    hw2.write_json(path,p)',start)
s=s[:start]+'''        adaptation='Three-scale signed Sobel gradient reconstruction adapted from general gradient-loss motivation,not the original absolute-gradient GDL formula; normal-only full-resolution AE.',
        technical_reference='https://arxiv.org/abs/1511.05440',official_test_loaded=False,official_test_evaluation_rounds=5,neural_training=True,new_neural_models=4,retained_controls=2,
        limitations='Same350 Train validation images reused extensively; partitions overlap; bootstrap excludes adaptive tuning history and fold dependence. Geometry uses weak fitting labels,whole pipeline supervised. Small clean normal MSE or gradient gaps cannot establish no overfitting. New loss may also reconstruct defects better and reduce contrast.')
''' +s[end:]
s=s.replace("    olddir=controls.OUT/controls.name(0.,seed)","    olddir=directory(0,seed)")
s=s.replace("order=torch.Generator().manual_seed(seed);random=torch.Generator().manual_seed(300000+seed);history=[]","order=torch.Generator().manual_seed(seed);history=[]")
s=s.replace(";draws=torch.randint(0,2**31-1,(200,),generator=random,dtype=torch.int64)","")
start=s.index('            x=torch.from_numpy(training');end=s.index('        fit=hw2.reconstruction_metrics',start)
s=s[:start]+'''            x=torch.from_numpy(training[indices[start:start+BATCH]]).to(device);optimizer.zero_grad(set_to_none=True)
            prediction=model(x);mse=F.mse_loss(prediction,x);penalty=gradient_loss(prediction,x)
            loss=mse+weight*penalty
            assert torch.isfinite(loss);loss.backward();optimizer.step();total+=np.array([float(loss.detach()),float(mse.detach()),float(penalty.detach())])*len(x)
''' +s[end:]
s=s.replace('training_jacobian_term','training_gradient_term').replace("probe_seed_sha256=hashlib.sha256(draws.numpy().tobytes()).hexdigest(),",'')
s=s.replace("reference_diagnostics(model,training[:32])","reference_diagnostics(model,training)")
s=s.replace("diagnostics=diagnostic,seconds=", "diagnostics=diagnostic,held_gradient_diagnostics=reference_diagnostics(model,normal),seconds=")
start=s.index("        results=[v2.read(directory");end=s.index('        for fs',start)
s=s[:start]+"        results=[v2.read(directory(j,seed)/'training_result.json') for j in range(3)]\n"+s[end:]
s=s.replace("                variance=[results[j]['diagnostics']['latent_image_variance']/control['latent_image_variance'] for j in selected]\n",'')
start=s.index('                    neural_normal_mse_gap_ratio=');end=s.index('    return rows',start)
s=s[:start]+"                    neural_normal_mse_gap_ratio=max(results[j]['eval_normal_mse_gap_ratio'] for j in selected)))\n"+s[end:]
s=s.replace(" and r['minimum_latent_variance_ratio']>=.25 and r['maximum_latent_variance_ratio']<=4 and r['maximum_decoder_rms_ratio']<=2",'')
s=s.replace('Normal-only convolutional contractive AE, fixed budgets and nested Train F1.\n\nStochastic unbiased encoder-Jacobian norm estimate, not finite differences.\nThis untied convolutional adaptation is not an exact ICML2011 reproduction.','Normal-only AE with fixed multiscale signed Sobel reconstruction loss.')
(r/'gradient_v32.py').write_text(s,encoding='utf-8')
