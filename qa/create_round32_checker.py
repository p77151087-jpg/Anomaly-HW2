"""Create new gradient audit while retaining independently defined dense masks."""
from pathlib import Path
r=Path(__file__).resolve().parents[1]
s=(r/'scripts/check_round31.py').read_text(encoding='utf-8').replace('VAE','gradient').replace('vae_v31','gradient_v32')
s=s.replace('from scripts import check_round25 as audit','from scripts import check_round25 as audit\nfrom qa.preflight_gradient32 import independent_numpy')
start=s.index('@torch.no_grad()');end=s.index('def close_dict',start)
s=s[:start]+'''@torch.no_grad()
def independent_diagnostics(model,images):
    device=next(model.parameters()).device;model.eval();square=absolute=0.;pixels=0;gradient=0.;number=0
    for start in range(0,len(images),4):
        x=torch.from_numpy(np.array(images[start:start+4])).to(device);e=(model(x)-x).cpu().numpy().astype(np.float64)
        square+=np.square(e).sum();absolute+=np.abs(e).sum();pixels+=e.size
        gradient+=independent_numpy(e)*len(x);number+=len(x)
    return dict(mse=float(square/pixels),mae=float(absolute/pixels),gradient_loss=float(gradient/number),images=number)


''' +s[end:]
s=s.replace("        for fs in new.FOLDS:","        diagnostics=[new.v2.read(new.OUT/f'control_diagnostics_{seed}.json')]+[dict(training=training[j]['diagnostics'],held=training[j]['held_gradient_diagnostics']) for j in [1,2]]\n        for fs in new.FOLDS:",1)
s=s.replace("                    minimum_active_channels=min(training[j]['diagnostics']['active_channels'] for j in selected),minimum_mean_kl=min(training[j]['diagnostics']['mean_kl'] for j in selected)","                    neural_normal_gradient_gap_ratio=max(diagnostics[j]['held']['gradient_loss']/diagnostics[j]['training']['gradient_loss']-1 for j in selected)")
s=s.replace("and r['minimum_active_channels']>=1 and r['minimum_mean_kl']>=.00001","and r['neural_normal_gradient_gap_ratio']<.10")
start=s.index('    training_audit=[]');end=s.index("            residual=np.load",start)
s=s[:start]+'''    # Recompute coefficient calibration from fitting-only32 normals with NumPy Sobel arithmetic.
    model=new.controls.DropoutAutoencoder(0.).to(device);ref=new.directory(0,42)/'last.pt'
    model.load_state_dict(torch.load(ref,map_location='cpu',weights_only=True)['state_dict'])
    calibration=new.v2.read(new.OUT/'calibration.json');measured=independent_diagnostics(model,training[:32])
    close_dict({k:measured[k] for k in calibration['reference']},calibration['reference'])
    assert calibration['images']==p['training_images'][:32] and calibration['checkpoint_sha256']==new.sha(ref)
    assert calibration['lambdas']==p['lambdas']
    assert np.allclose(calibration['lambdas'],[a['reference_fraction']*measured['mse']/measured['gradient_loss'] for a in new.ARMS],rtol=3e-6,atol=0)
    training_audit=[];maximum_residual_error=0.
    old_protocol=new.v2.read(new.RETAINED/'input_protocol.json')
    for seed in new.SEEDS:
        for arm in range(3):
            d=new.directory(arm,seed);result=new.v2.read(d/'training_result.json');h=new.v2.read(d/'history.json');state=torch.load(d/'last.pt',map_location='cpu',weights_only=True)
            assert result['checkpoint_sha256']==new.sha(d/'last.pt') and result['history_sha256']==new.sha(d/'history.json')
            if arm==0:
                assert result['source_sha256']==new.sha(new.ROOT/'contractive_v30.py')==old_protocol['source_sha256']['contractive_v30.py']
                assert result['input_protocol_sha256']==new.sha(new.RETAINED/'input_protocol.json') and state['settings']==old_protocol['settings']
            else:
                assert result['source_sha256']==new.sha(new.ROOT/'gradient_v32.py') and result['input_protocol_sha256']==digest and state['settings']==p['settings']
            assert result['selected_epoch']==state['epoch']==20 and len(h)==20 and state['lambda_value']==result['lambda_value']==p['lambdas'][arm]
            new.hw2.seed_everything(seed);model=new.controls.DropoutAutoencoder(0.).to(device)
            initial=new.controls.weights_sha(model.state_dict());assert initial==result['initial_weights_sha256']==state['initial_weights_sha256']==new.v2.read(new.directory(0,seed)/'training_result.json')['initial_weights_sha256']
            assert result['parameters']==sum(q.numel() for q in model.parameters())==518129
            order=torch.Generator().manual_seed(seed);reference_history=new.v2.read(new.directory(0,seed)/'history.json')
            for epoch,row in enumerate(h,1):
                ix=torch.randperm(800,generator=order).numpy();assert row['epoch']==epoch and row['minibatch_order_sha256']==hashlib.sha256(ix.tobytes()).hexdigest()==reference_history[epoch-1]['minibatch_order_sha256']
                value=row['training_gradient_term'] if arm else row['training_jacobian_term']
                assert np.isfinite([row['training_objective'],row['training_mse_term'],value]).all() and value>=0
                assert abs(row['training_objective']-row['training_mse_term']-p['lambdas'][arm]*value)<1e-7
            model.load_state_dict(state['state_dict']);model.eval();fit=independent_diagnostics(model,training);held=independent_diagnostics(model,normal)
            close_dict({k:fit[k] for k in ['mse','mae']},result['clean_eval_training']);close_dict({k:held[k] for k in ['mse','mae']},result['clean_eval_validation_normal'])
            assert np.isclose(result['eval_normal_mse_gap_ratio'],result['clean_eval_validation_normal']['mse']/result['clean_eval_training']['mse']-1,atol=1e-12)
            if arm==0:
                saved=new.v2.read(new.OUT/f'control_diagnostics_{seed}.json');assert saved['checkpoint_sha256']==result['checkpoint_sha256'] and saved['input_protocol_sha256']==digest
                expected_fit,expected_held=saved['training'],saved['held']
            else:expected_fit,expected_held=result['diagnostics'],result['held_gradient_diagnostics']
            close_dict({k:fit[k] for k in expected_fit},expected_fit);close_dict({k:held[k] for k in expected_held},expected_held)
''' +s[end:]
s=s.replace("==r['checkpoint_sha256']","==result['checkpoint_sha256']")
s=s.replace('noise_seed_stream_verified=True,','').replace('kl_and_latent_diagnostics_recomputed=True','multiscale_gradient_diagnostics_recomputed=True,retained_control=(arm==0)')
s=s.replace('analytic_kl_and_reparameterization_gradients_preflight_verified=True,all_clean_normal_metrics_and_vae_diagnostics_recomputed=True','independent_sobel_and_parameter_gradient_preflight_verified=True,calibration_recomputed_from_fitting_normals=True,all_clean_normal_and_gradient_metrics_recomputed=True,new_neural_models=4,retained_controls=2')
# Reproduce each retained outer control exactly; inner splits intentionally differ.
s=s.replace("old=new.v2.read(new.ORIGINAL/f'validation_{fs}.json');seen=[];cfg=p['geometry_config']", "old=new.v2.read(new.ORIGINAL/f'validation_{fs}.json');retained=new.v2.read(new.RETAINED/f'validation_{seed}_{fs}_3020.json');seen=[];cfg=p['geometry_config']")
s=s.replace("                    assert f['original_counts']==origin['held_out_counts'];", "                    assert f['candidates'][0]['held_out_counts']==retained['folds'][f['fold']]['candidates'][0]['held_out_counts']\n                    assert f['original_counts']==origin['held_out_counts'];")
(r/'scripts/check_round32.py').write_text(s,encoding='utf-8')
