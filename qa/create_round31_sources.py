"""Create new, separately frozen VAE experiment from retained nested evaluator."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
s=(ROOT/'contractive_v30.py').read_text(encoding='utf-8')
s=s.replace('optimization_v30','optimization_v31').replace('contractive_v30','vae_v31').replace('Round30','Round31').replace('INNER=3020;INNER_REPLICATION=23020','INNER=3120;INNER_REPLICATION=23120')
start=s.index('ARMS=');end=s.index('sha=base.sha')
s=s[:start]+'''ARMS=[dict(index=0,name='spatial_ae',beta=0.),dict(index=1,name='vae_weak',beta=.0001),dict(index=2,name='vae_strong',beta=.001)]
SOURCES=['vae_v31.py','qa/preflight_vae31.py','scripts/check_round31.py','scripts/run_round31.py']
DEPS=base.DEPS+['ssim_v24.py','fourier_v25.py','scripts/check_round25.py','qa/preflight_fourier25.py']
SETTINGS=dict(architecture='Compact encoder128x32x32,Conv1x1 mean/logvar heads16x32x32,Conv1x1 lift128,retained decoder; no dropout,BN or skips. Same instantiated heads in AE control; its unused variance head receives no gradients.',
    training='800normal Train images,512x512,Adam.001,batch4,FP32 without TF32,20fixedepochs; matched initialization and minibatch order across all3arms',
    objective='MSE + beta*min(epoch/5,1)*mean_latent[.5*(mu^2+exp(logvar)-1-logvar)]; logvar clipped[-10,10]. Control decodes mu with no noise or KL.',
    inference='All arms deterministically decode posterior mean mu; stochastic reconstruction only during VAE training. Not an MC predictive likelihood score.',
    noise_rng='Independent CPU Generator seed310000+seed emits200int64noise_seeds per epoch; device Generator draws iid standard-normal epsilon, same stream across VAE arms.',
    scoring='Signed mean-reconstruction residual replaces compact member of original3AE RMS3 agreement. No new scale or scoreblend; threshold.06,border8,closing3,area12,elongation1.5 and geometry policy fixed.',
    diagnostics='Epoch first32 training/held clean mean reconstruction; final all800/200. First32 fitting images: per-element KL,posterior variance,mean-square mu,imagewise mu variance,active channels(variance>.0001),logvar clipping fraction.',
    interpretation='Weighted diagonal Gaussian spatial VAE adaptation with 5epoch KL warmup; not a reproduction or a normalized evidence/lhood comparison. Nonzero KL alone cannot prove useful latents.')
GATES=dict(base.GATES,minimum_selected_active_channels=1,minimum_selected_mean_kl=.00001)
''' +s[end:]
start=s.index('def probe_like');end=s.index('def prepare')
s=s[:start]+'''class SpatialVAE(torch.nn.Module):
    def __init__(self):
        super().__init__();backbone=controls.DropoutAutoencoder(0.)
        self.encoder=backbone.encoder;self.mu=torch.nn.Conv2d(128,16,1);self.logvar=torch.nn.Conv2d(128,16,1)
        self.lift=torch.nn.Conv2d(16,128,1);self.decoder=backbone.decoder
        # Start at unit posterior variance; gradients can immediately learn uncertainty.
        torch.nn.init.zeros_(self.logvar.weight);torch.nn.init.zeros_(self.logvar.bias)
    def encode(self,x):
        h=self.encoder(x);return self.mu(h),self.logvar(h).clamp(-10,10)
    def decode(self,z):return self.decoder(self.lift(z))
    def forward(self,x):return self.decode(self.encode(x)[0])


def reparameterize(mu,logvar,seed):
    g=torch.Generator(device=mu.device).manual_seed(int(seed))
    epsilon=torch.randn(mu.shape,device=mu.device,dtype=mu.dtype,generator=g)
    return mu+torch.exp(.5*logvar)*epsilon


def kl_divergence(mu,logvar):return .5*(mu.square()+logvar.exp()-1-logvar).mean()


@torch.inference_mode()
def reference_diagnostics(model,images):
    model.eval();device=next(model.parameters()).device;mus=[];vars=[];kls=[];clipped=0;elements=0
    for start in range(0,len(images),BATCH):
        x=torch.from_numpy(np.array(images[start:start+BATCH])).to(device);mu,lv=model.encode(x)
        mus.append(mu.cpu().double().numpy());vars.append(float(lv.exp().mean()));kls.append(float(kl_divergence(mu,lv)))
        clipped+=int(((lv<=-10)|(lv>=10)).sum());elements+=lv.numel()
    mu=np.concatenate(mus);variation=mu.var(axis=0)
    return dict(mean_kl=float(np.mean(kls)),posterior_variance=float(np.mean(vars)),mu_square=float(np.mean(mu**2)),
        latent_image_variance=float(variation.mean()),active_channels=int(np.sum(variation.mean(axis=(1,2))>.0001)),
        logvar_clipping_fraction=clipped/elements,images=len(images))


''' +s[end:]
s=s.replace("optimization_v29","optimization_v30")
start=s.index('    # Verify retained reference controls');end=s.index('    p=dict(',start)
s=s[:start]+'''    inputs=[hw2.RESULTS/'splits.json',base.v4.OUT/'frozen_selection.json',hw2.RESULTS/'optimization_v30/verification.json',hw2.RESULTS/'optimization_v30/input_protocol.json',
        ORIGINAL/'validation_components.json',*[ORIGINAL/f'validation_{fs}.json' for fs in FOLDS],
        *[v2.CACHE/n for n in ['images.npy','truth.npy','denoise_seed42.npy','denoise_seed123.npy']]]
    inputs += [hw2.RESULTS/n for n in frozen['checkpoint_sha256']]+[ROOT/r['image'] for r in training]
''' +s[end:]
s=s.replace("arms=ARMS,lambdas=c['lambdas'],gates=GATES","arms=ARMS,gates=GATES")
s=s.replace('FP32MSE/weak/strong','matched spatial AE/weak VAE/strong VAE').replace('inner23020','inner23120')
start=s.index("        adaptation=");end=s.index('    hw2.write_json(path,p)',start)
s=s[:start]+'''        adaptation='Diagonal Gaussian spatial latent,weighted KL,5epoch linear warmup,MSE,normal-only training. Matched deterministic spatial AE controls architecture changes. Not exact original VAE reproduction.',
        technical_reference='https://arxiv.org/abs/1312.6114',official_test_loaded=False,official_test_evaluation_rounds=5,neural_training=True,
        limitations='Same350 Train validation images reused extensively; partitions overlap; bootstrap excludes adaptive tuning history and fold dependence. Geometry uses weak fitting labels,whole pipeline supervised. Small clean MSE gap does not establish no overfitting. Spatial KL and active-channel checks cannot rule out all posterior collapse or uninformative latents.')
''' +s[end:]
s=s.replace("hw2.write_json(path,p);print(dict(frozen_lambdas=c['lambdas']),flush=True);return p","hw2.write_json(path,p);print(dict(frozen_betas=[a['beta'] for a in ARMS]),flush=True);return p")
s=s.replace('model=controls.DropoutAutoencoder(0.).to(device)','model=SpatialVAE().to(device)')
start=s.index('    olddir=');end=s.index('    for epoch',start)
s=s[:start]+'''    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    order=torch.Generator().manual_seed(seed);random=torch.Generator().manual_seed(310000+seed);history=[];began=time.time();weight=ARMS[arm]['beta']
''' +s[end:]
s=s.replace("        assert oh==old[epoch-1]['minibatch_order_sha256'];draws=","        draws=")
start=s.index('            x=torch.from_numpy(training');end=s.index('        fit=hw2.reconstruction_metrics',start)
s=s[:start]+'''            x=torch.from_numpy(training[indices[start:start+BATCH]]).to(device);optimizer.zero_grad(set_to_none=True)
            mu,lv=model.encode(x);z=reparameterize(mu,lv,draws[k]) if weight>0 else mu
            mse=F.mse_loss(model.decode(z),x);penalty=kl_divergence(mu,lv) if weight>0 else mse.new_zeros(())
            loss=mse+weight*min(epoch/5,1)*penalty
            assert torch.isfinite(loss);loss.backward();optimizer.step();total+=np.array([float(loss.detach()),float(mse.detach()),float(penalty.detach())])*len(x)
''' +s[end:]
s=s.replace('training_jacobian_term','training_kl_term').replace('probe_seed_sha256','noise_seed_sha256').replace('lambda_value','beta').replace("p['lambdas'][arm]","ARMS[arm]['beta']")
start=s.index("        results=[v2.read(directory");end=s.index("        for fs",start)
s=s[:start]+"        results=[v2.read(directory(j,seed)/'training_result.json') for j in range(3)]\n"+s[end:]
s=s.replace("                variance=[results[j]['diagnostics']['latent_image_variance']/control['latent_image_variance'] for j in selected]\n",'')
start=s.index("                    neural_normal_mse_gap_ratio=");end=s.index('    return rows',start)
s=s[:start]+'''                    neural_normal_mse_gap_ratio=max(results[j]['eval_normal_mse_gap_ratio'] for j in selected),
                    minimum_active_channels=min(results[j]['diagnostics']['active_channels'] for j in selected),
                    minimum_mean_kl=min(results[j]['diagnostics']['mean_kl'] for j in selected)))
''' +s[end:]
s=s.replace("and r['minimum_latent_variance_ratio']>=.25 and r['maximum_latent_variance_ratio']<=4 and r['maximum_decoder_rms_ratio']<=2", "and r['minimum_active_channels']>=1 and r['minimum_mean_kl']>=.00001")
s=s.replace('Normal-only convolutional contractive AE, fixed budgets and nested Train F1.\n\nStochastic unbiased encoder-Jacobian norm estimate, not finite differences.\nThis untied convolutional adaptation is not an exact ICML2011 reproduction.','Normal-only small spatial VAE with matched AE and nested Train F1.')
(ROOT/'vae_v31.py').write_text(s,encoding='utf-8')
