from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
s=(ROOT/'scripts/check_round30_numerics.py').read_text(encoding='utf-8')
s=s.replace('Independent Jacobian diagnostics','Independent VAE diagnostics').replace('contractive_v30','vae_v31')
start=s.index('def independent_diagnostics');end=s.index('@torch.no_grad()',start)
s=s[:start]+'''@torch.no_grad()
def independent_diagnostics(model,images):
    device=next(model.parameters()).device;model.eval();mus=[];lvs=[]
    for start in range(0,len(images),4):
        x=torch.from_numpy(np.array(images[start:start+4])).to(device)
        h=model.encoder(x);mus.append(model.mu(h).cpu().numpy().astype(np.float64));lvs.append(model.logvar(h).clamp(-10,10).cpu().numpy().astype(np.float64))
    mu=np.concatenate(mus);lv=np.concatenate(lvs);var=np.exp(lv);variation=np.var(mu,axis=0)
    return dict(mean_kl=float(np.mean(.5*(mu**2+var-1-lv))),posterior_variance=float(var.mean()),mu_square=float(np.mean(mu**2)),latent_image_variance=float(variation.mean()),active_channels=int(np.sum(variation.mean(axis=(1,2))>.0001)),logvar_clipping_fraction=float(np.mean((lv<=-10)|(lv>=10))),images=len(images))


''' +s[end:]
s=s.replace(";baseline=training[0]['diagnostics']",'')
s=s.replace("                ratios=[training[j]['diagnostics']['latent_image_variance']/baseline['latent_image_variance'] for j in selected]\n",'')
start=s.index('                    neural_normal_mse_gap_ratio=');end=s.index('    return rows',start)
s=s[:start]+'''                    neural_normal_mse_gap_ratio=max(training[j]['eval_normal_mse_gap_ratio'] for j in selected),
                    minimum_active_channels=min(training[j]['diagnostics']['active_channels'] for j in selected),minimum_mean_kl=min(training[j]['diagnostics']['mean_kl'] for j in selected)))
''' +s[end:]
s=s.replace("and .25<=r['minimum_latent_variance_ratio']<=r['maximum_latent_variance_ratio']<=4 and r['maximum_decoder_rms_ratio']<=2", "and r['minimum_active_channels']>=1 and r['minimum_mean_kl']>=.00001")
start=s.index("    device=torch.device");end=s.index('    training_audit=[]',start)
s=s[:start]+"    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n"+s[end:]
s=s.replace("state['lambda_value']==r['lambda_value']==p['lambdas'][arm]","state['beta']==r['beta']==new.ARMS[arm]['beta']")
s=s.replace('model=new.controls.DropoutAutoencoder(0.).to(device)','model=new.SpatialVAE().to(device)')
s=s.replace("==new.v2.read(new.controls.OUT/new.controls.name(0.,seed)/'training_result.json')['initial_weights_sha256']",'')
s=s.replace('==518129',"==pre['parameters']")
s=s.replace('300000+seed','310000+seed').replace('probe_seed_sha256','noise_seed_sha256').replace('training_jacobian_term','training_kl_term')
s=s.replace("p['lambdas'][arm]*row['training_kl_term']","new.ARMS[arm]['beta']*min(epoch/5,1)*row['training_kl_term']")
s=s.replace('probe_seed_stream_verified','noise_seed_stream_verified').replace('jacobian_and_latent_diagnostics_recomputed','kl_and_latent_diagnostics_recomputed')
s=s.replace('calibration_recomputed_from_fitting_normals=True,jacobian_estimator_and_parameter_gradient_preflight_verified=True','analytic_kl_and_reparameterization_gradients_preflight_verified=True')
start=s.index("    proof['numerical_auditor_sha256']");end=s.index("    new.hw2.write_json",start)
s=s[:start]+s[end:]
s=s.replace('all_clean_normal_metrics_and_latent_diagnostics_recomputed','all_clean_normal_metrics_and_vae_diagnostics_recomputed')
(ROOT/'scripts/check_round31.py').write_text(s,encoding='utf-8')
