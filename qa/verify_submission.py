"""Final artifact checks, without rerunning training or changing selections."""
import ast
import hashlib
import json
from pathlib import Path
import zipfile
import nbformat

root = Path(__file__).resolve().parents[1]
path = root / "submission/AD_HW2.ipynb"
notebook = nbformat.read(path, as_version=4)
nbformat.validate(notebook)
code_count = embedded_count = line_ending_checks = 0
for candidate in [*root.glob("*.py"), *(root / "scripts").glob("*.py")]:
    ast.parse(candidate.read_text(encoding="utf-8"))
for cell in notebook.cells:
    if cell.cell_type != "code":
        continue
    assert cell.execution_count is None and not cell.outputs
    code_count += 1
    source = cell.source
    if source.startswith("%%writefile "):
        header, source = source.split("\n", 1)
        target = root / header.split(" ", 1)[1]
        assert source == target.read_text(encoding="utf-8"), str(target)
        embedded_count += 1
        if target.suffix != ".py":
            continue
    tree = ast.parse(source)
    if source.startswith('# Restore exact source bytes after %%writefile'):
        hashes = next(ast.literal_eval(node.value) for node in tree.body
                      if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'source_byte_hashes' for t in node.targets))
        assert hashes
        for name, expected in hashes.items():
            assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected, name
        line_ending_checks += 1
assert line_ending_checks == 6
out = root / "results/optimization_v2"
read = lambda path: json.loads(path.read_text(encoding="utf-8"))
result, frozen = read(out / "test.json"), read(out / "frozen_selection.json")
assert result["selection_frozen_before_test"] == frozen
assert hashlib.sha256((root / "optimize_hw2.py").read_bytes()).hexdigest() == frozen["optimizer_sha256"]
assert hashlib.sha256((root / "hw2.py").read_bytes()).hexdigest() == frozen["hw2_sha256"]
metrics = result["pixel_metrics"]
assert sum(metrics[key] for key in ("tp", "fp", "fn", "tn")) == 1150 * 512 * 512
assert abs(metrics["f1"] - 2 * metrics["tp"] / (2 * metrics["tp"] + metrics["fp"] + metrics["fn"])) < 1e-12
assert metrics["f1"] > .4702459666754827
assert [len(read(out / name)) for name in ("score_search.json", "region_search.json", "region_refine_search.json")] == [60, 96, 72]
third = read(root / 'results/optimization_v3/test.json')
frozen3 = read(root / 'results/optimization_v3/frozen_selection.json')
assert third['frozen_selection'] == frozen3
assert frozen3['frozen_at'] < third['evaluated_at']
for name, value in frozen3['source_sha256'].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == value
for name, value in frozen3['checkpoint_sha256'].items():
    assert hashlib.sha256((root / 'results' / name).read_bytes()).hexdigest() == value
for label, count in [('pixel_metrics', 1150*512*512), ('image_metrics_separate', 1150)]:
    metric = third[label]
    assert sum(metric[key] for key in ('tp', 'fp', 'fn', 'tn')) == count
    assert abs(metric['f1'] - 2*metric['tp']/(2*metric['tp']+metric['fp']+metric['fn'])) < 1e-12
assert third['goal_achieved_pixel_f1_over_096'] == (third['pixel_metrics']['f1'] > .96)
per_image = read(root / 'results/optimization_v3/test_per_image.json')
assert len(per_image) == 1150
assert [sum(row['counts'][i] for row in per_image) for i in range(4)] == [third['pixel_metrics'][key] for key in ('tp', 'fp', 'fn', 'tn')]
assert read(root / 'results/round3_verification.json')['passed']
fourth = read(root / 'results/optimization_v4/test.json')
frozen4 = read(root / 'results/optimization_v4/frozen_selection.json')
assert fourth['frozen_at'] == frozen4['frozen_at'] < fourth['evaluated_at']
for name, value in frozen4['source_sha256'].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == value
for name, value in frozen4['checkpoint_sha256'].items():
    assert hashlib.sha256((root / 'results' / name).read_bytes()).hexdigest() == value
for label, count in [('pixel_metrics', 1150*512*512), ('image_metrics_separate', 1150)]:
    metric = fourth[label]
    assert sum(metric[key] for key in ('tp', 'fp', 'fn', 'tn')) == count
    assert abs(metric['f1'] - 2*metric['tp']/(2*metric['tp']+metric['fp']+metric['fn'])) < 1e-12
assert fourth['goal_achieved_pixel_f1_over_096'] == (fourth['pixel_metrics']['f1'] > .96)
per_image4 = read(root / 'results/optimization_v4/test_per_image.json')
assert [r['image'] for r in per_image4] == [r['image'] for r in per_image]
assert [sum(row['counts'][i] for row in per_image4) for i in range(4)] == [fourth['pixel_metrics'][key] for key in ('tp', 'fp', 'fn', 'tn')]
assert read(root / 'results/optimization_v4/verification.json')['passed']
fifth = read(root / 'results/bottleneck_v5/verification.json')
assert fifth['passed'] and not fifth['official_test_loaded'] and not fifth['adopt_candidate']
assert fifth['native_validation_masks_verified'] == 350
for name, value in fifth['source_sha256'].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == value
assert len(read(root / 'results/bottleneck_v5/trend_probe.json')['rows']) == 8
assert len(read(root / 'results/bottleneck_v5/weighting_probe.json')['rows']) == 8
assert len(read(root / 'results/signedcurve_v5/exploration.json')['rows']) == 12
sixth=read(root/'results/optimization_v6/verification.json')
assert sixth['passed'] and not sixth['official_test_loaded'] and not sixth['adopt_candidate']
assert sixth['restored_predictions_verified']==700
assert len(sixth['experiments'])==6
for name,value in sixth['source_sha256'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value
assert len(read(root/'results/patchkernel_v6/exploration.json')['rows'])==7
seventh=read(root/'results/optimization_v7/verification.json')
assert seventh['passed'] and not seventh['official_test_loaded'] and not seventh['adopt_candidate']
assert seventh['restored_predictions_verified']==2100 and len(seventh['experiments'])==6
for name,value in seventh['source_sha256'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value
eighth=read(root/'results/optimization_v8/verification.json')
assert eighth['passed'] and not eighth['official_test_loaded'] and not eighth['adopt_candidate']
assert eighth['restored_predictions_verified']==2800 and len(eighth['experiments'])==8
assert len(eighth['matched_controls'])==4 and eighth['prediction_inputs_stripped_of_labels_verified']
for name,value in eighth['source_sha256'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value
for name,value in eighth['checkpoint_sha256'].items():
    assert hashlib.sha256((root/'results/optimization_v8'/name).read_bytes()).hexdigest()==value
ninth=read(root/'results/optimization_v9/verification.json')
assert ninth['passed'] and not ninth['official_test_loaded'] and not ninth['adopt_candidate']
assert ninth['restored_predictions_verified']==1400 and len(ninth['experiments'])==4
assert ninth['fold_encoders_verified']==20 and ninth['fold_only_proxy_rules_verified']
assert ninth['identical_round8_synthetic_crops_verified']==1697
for name,value in ninth['source_sha256'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value
for name,value in ninth['checkpoint_sha256'].items():
    assert hashlib.sha256((root/'results/optimization_v9'/name).read_bytes()).hexdigest()==value
tenth=read(root/'results/optimization_v10/verification.json')
assert tenth['passed'] and not tenth['official_test_loaded'] and not tenth['adopt_candidate']
assert tenth['restored_predictions_verified']==1400 and len(tenth['experiments'])==4
assert tenth['fold_encoders_verified']==20 and tenth['fold_only_sampling_and_proxy_rules_verified']
assert tenth['matched_real_trainer_verified'] and tenth['background_group_isolation_verified']
for name,value in tenth['source_sha256'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value
for name,value in tenth['checkpoint_sha256'].items():
    assert hashlib.sha256((root/'results/optimization_v10'/name).read_bytes()).hexdigest()==value
assert len(tenth['checkpoint_sha256'])==40
eleventh=read(root/'results/optimization_v11/verification.json')
assert eleventh['passed'] and not eleventh['official_test_loaded'] and not eleventh['adopt_candidate']
assert eleventh['held_predictions_restored']==2800 and eleventh['fitting_predictions_restored']==11200
assert eleventh['reused_fit_only_encoders_verified']==20 and len(eleventh['experiments'])==8
assert eleventh['matched_sampling_signatures_verified']==640
assert eleventh['dropout_disabled_at_evaluation_verified'] and eleventh['identical_initialization_verified']
for name,value in eleventh['source_sha256'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value
for name,value in eleventh['checkpoint_sha256'].items():
    assert hashlib.sha256((root/'results/optimization_v11'/name).read_bytes()).hexdigest()==value
assert len(eleventh['checkpoint_sha256'])==40
twelfth=read(root/'results/optimization_v12/verification.json')
assert twelfth['passed'] and not twelfth['official_test_loaded'] and not twelfth['adopt_candidate']
assert twelfth['held_predictions_restored']==5600 and twelfth['fitting_predictions_restored']==22400
assert twelfth['residual_images_restored']==2800 and twelfth['ae_count']==8
assert len(twelfth['experiments'])==16 and twelfth['matched_minibatch_signatures_verified']==160
assert twelfth['identical_initialization_verified'] and twelfth['fixed_final_epoch_verified']
assert twelfth['eval_dropout_disabled_verified'] and twelfth['fitting_only_geometry_verified']
assert twelfth['fresh_ae_residual_held_predictions_restored']==5600
assert all(r['total_held_mask_drift_pixels']==0 and r['maximum_held_f1_drift']==0 for r in twelfth['numerical_restoration'])
for name,value in twelfth['source_sha256'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value
for name,value in twelfth['checkpoint_sha256'].items():
    assert hashlib.sha256((root/'results/optimization_v12'/name).read_bytes()).hexdigest()==value
assert len(twelfth['checkpoint_sha256'])==8
thirteenth=read(root/'results/optimization_v13/verification.json')
assert thirteenth['passed'] and not thirteenth['official_test_loaded'] and not thirteenth['adopt_candidate']
assert thirteenth['held_predictions_restored']==3500 and thirteenth['fitting_predictions_restored']==14000
assert thirteenth['fresh_residual_held_predictions_restored']==3500 and len(thirteenth['experiments'])==10
assert thirteenth['signed_residual_maps_restored']==3150 and thirteenth['normal_reconstruction_records_restored']==24
assert thirteenth['normal_input_images_verified']==1000 and thirteenth['neural_checkpoint_hashes_unchanged']
assert thirteenth['inverse_pixel_permutations_verified'] and thirteenth['fitting_only_geometry_verified']
assert thirteenth['maximum_f1_drift']<1e-5
for name,value in thirteenth['source_sha256'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value
for name,value in thirteenth['evidence_sha256'].items():
    assert hashlib.sha256((root/'results/optimization_v13'/name).read_bytes()).hexdigest()==value
fourteenth=read(root/'results/optimization_v14/verification.json')
assert fourteenth['passed'] and not fourteenth['official_test_loaded'] and not fourteenth['adopt_candidate']
assert fourteenth['held_predictions_restored']==1400 and fourteenth['fitting_predictions_restored']==5600
assert fourteenth['inner_predictions_restored']==1400 and fourteenth['auxiliary_training_normal_predictions']==16000
assert fourteenth['checkpoint_count']==40 and len(fourteenth['experiments'])==6
assert fourteenth['image_grouped_inner_outer_folds_verified'] and fourteenth['inner_only_selection_verified']
assert fourteenth['fitting_only_normalization_verified'] and fourteenth['matched_input_sampling_verified']
assert fourteenth['fixed_ae_checkpoints_unchanged'] and fourteenth['fp32_restored_counts_exact']
for name,value in fourteenth['source_sha256'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value
for name,value in fourteenth['checkpoint_sha256'].items():
    assert hashlib.sha256((root/'results/optimization_v14'/name).read_bytes()).hexdigest()==value
for name,value in fourteenth['evidence_sha256'].items():
    assert hashlib.sha256((root/'results/optimization_v14'/name).read_bytes()).hexdigest()==value
fifteenth=read(root/'results/optimization_v15/verification.json')
assert fifteenth['passed'] and not fifteenth['official_test_loaded'] and not fifteenth['adopt_candidate']
round15_groups=8 if fifteenth['robustness_seed123_performed'] else 6
assert fifteenth['held_predictions_restored']==round15_groups*350
assert fifteenth['fitting_predictions_restored']==round15_groups*1400
assert fifteenth['inner_predictions_restored']==round15_groups*350
assert fifteenth['new_checkpoint_count']==(40 if fifteenth['robustness_seed123_performed'] else 20)
assert fifteenth['inherited_checkpoints_unchanged']==40 and fifteenth['inner_threshold_tables_verified']==20
assert fifteenth['inner_only_threshold_epoch_selection_verified'] and fifteenth['fitting_only_normalization_verified']
assert fifteenth['image_grouped_inner_outer_folds_verified'] and fifteenth['initialization_matches_old_unet_seed42']
assert fifteenth['fixed_ae_checkpoints_unchanged'] and fifteenth['fp32_restored_counts_exact']
for name,value in fifteenth['source_sha256'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value
for name,value in fifteenth['checkpoint_sha256'].items():
    assert hashlib.sha256((root/'results/optimization_v15'/name).read_bytes()).hexdigest()==value
for name,value in fifteenth['evidence_sha256'].items():
    assert hashlib.sha256((root/'results/optimization_v15'/name).read_bytes()).hexdigest()==value
sixteenth=read(root/'results/optimization_v16/verification.json')
assert sixteenth['passed'] and not sixteenth['official_test_loaded'] and not sixteenth['adopt_candidate']
assert not sixteenth['neural_training_performed'] and not sixteenth['neural_seed_replication_performed']
assert sixteenth['held_predictions_restored']==2800 and sixteenth['fitting_predictions_restored']==11200
assert sixteenth['inner_predictions_restored']==2800 and sixteenth['inner_candidate_tables_verified']==1470
assert sixteenth['inherited_unet_checkpoint_count']==20 and sixteenth['plain_control_counts_exact']==3500
assert sixteenth['independent_dense_selected_masks_verified']==10500
assert sixteenth['all_60_prior_unet_checkpoint_hashes_unchanged'] and sixteenth['fixed_ae_checkpoints_unchanged']
assert sixteenth['inner_only_geometry_selection_verified'] and sixteenth['image_grouped_inner_outer_folds_verified']
for name,value in sixteenth['source_sha256'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value
for name,value in sixteenth['inherited_unet_checkpoint_sha256'].items():
    assert hashlib.sha256((root/'results/optimization_v15'/name).read_bytes()).hexdigest()==value
for name,value in sixteenth['evidence_sha256'].items():
    assert hashlib.sha256((root/'results/optimization_v16'/name).read_bytes()).hexdigest()==value
seventeenth=read(root/'results/optimization_v17/verification.json')
assert seventeenth['passed'] and not seventeenth['official_test_loaded']
assert seventeenth['complete_joint_training'] and seventeenth['official_full_width_networks']
assert seventeenth['fixed_ae_and_prior_unet_hashes_unchanged']
assert seventeenth['checkpoint_count']==10*len(seventeenth['neural_initializations'])
assert seventeenth['candidate_tables_verified']==180*len(seventeenth['neural_initializations'])
assert seventeenth['candidate_predictions_restored']==63000*len(seventeenth['neural_initializations'])
for name,value in seventeenth['source_sha256'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value
for name,value in seventeenth['checkpoint_sha256'].items():
    h=hashlib.sha256()
    with (root/'results/optimization_v17'/name).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    assert h.hexdigest()==value
assert seventeenth['preflight']['full_joint_gradient_flow_verified']
diagnosis17=read(root/'results/optimization_v17/synthetic_diagnosis.json')
assert diagnosis17['passed'] and diagnosis17['no_selection_performed'] and not diagnosis17['official_test_loaded']
assert diagnosis17['source_sha256']==hashlib.sha256((root/'scripts/diagnose_round17.py').read_bytes()).hexdigest()
audit17=read(root/'results/optimization_v17/supplementary_audit.json')
assert audit17['passed'] and audit17['no_selection_performed'] and not audit17['official_test_loaded']
assert audit17['exact_original_and_inner_folds_verified']==10*len(seventeenth['neural_initializations'])
assert audit17['finite_network_states_verified']==20*len(seventeenth['neural_initializations'])
assert audit17['source_sha256']==hashlib.sha256((root/'scripts/audit_round17.py').read_bytes()).hexdigest()
expanded17=read(root/'results/optimization_v17/expanded_calibration.json')
assert expanded17['passed'] and expanded17['exploratory_after_original_results'] and not expanded17['official_test_loaded']
assert expanded17['source_sha256']==hashlib.sha256((root/'scripts/recalibrate_round17.py').read_bytes()).hexdigest()
assert expanded17['protocol_sha256']==hashlib.sha256((root/'results/optimization_v17/expanded_calibration_protocol.json').read_bytes()).hexdigest()
eighteenth=read(root/'results/optimization_v18/verification.json')
assert eighteenth['passed'] and not eighteenth['official_test_loaded']
assert eighteenth['complete_joint_training'] and eighteenth['official_full_width_networks']
assert eighteenth['matched_initial_parameters_and_all_common_sampling_hashes']
assert eighteenth['exact_and_ellipse_input_pairs_identical'] and eighteenth['independent_dense_masks_and_original_inner_outer_folds_verified']
assert eighteenth['candidate_tables_verified']==720*len(eighteenth['neural_initializations'])
assert eighteenth['candidate_predictions_restored']==252000*len(eighteenth['neural_initializations'])
assert eighteenth['checkpoint_count']==40*len(eighteenth['neural_initializations'])
for name,value in eighteenth['source_sha256'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value
for name,value in eighteenth['checkpoint_sha256'].items():
    h=hashlib.sha256()
    with (root/'results/optimization_v18'/name).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    assert h.hexdigest()==value
nineteenth=read(root/'results/optimization_v19/verification.json')
assert nineteenth['passed'] and not nineteenth['official_test_loaded']
assert nineteenth['matched_initialization_all_100_common_sampling_and_target_and_reference_rgb_hashes']
assert nineteenth['independent_dense_masks_and_inner_outer_choices_verified']
assert nineteenth['frozen_round18_and_ae_and_unet_unchanged'] and nineteenth['primary_arm']=='gray'
assert nineteenth['candidate_tables_verified']==360*len(nineteenth['neural_initializations'])
assert nineteenth['candidate_image_predictions_verified']==126000*len(nineteenth['neural_initializations'])
assert nineteenth['new_checkpoints_restored']==10+20*(len(nineteenth['neural_initializations'])-1)
for name,value in nineteenth['source_sha256'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value
for name,value in nineteenth['new_checkpoint_sha256'].items():
    h=hashlib.sha256()
    with (root/'results/optimization_v19'/name).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    assert h.hexdigest()==value
twentieth=read(root/'results/optimization_v20/verification.json')
twentyfirst=read(root/'results/optimization_v21/verification.json')
assert twentieth['passed'] and twentyfirst['passed'] and not twentieth['official_test_loaded'] and not twentyfirst['official_test_loaded']
assert twentieth['new_checkpoints_restored']==30+(40 if twentieth['repeat_gate']['repeat_seed123'] else 0)
assert twentieth['candidate_tables_verified']==twentieth['new_checkpoints_restored']*18
assert twentieth['candidate_image_predictions_verified']==twentieth['candidate_tables_verified']*350
revision=twentieth['audit_revision']
assert revision['all_original_assertions_retained'] and revision['probability_cache_and_independent_stitch_both_bitwise_exact']
assert revision['frozen_experiment_sources_unchanged'] and revision['diagnostic']['corrected_exact']
assert revision['diagnostic']['corrected_max_absolute_difference']==0
for name,key in [('scripts/check_round20.py','frozen_auditor_sha256'),('scripts/check_round20_layout.py','corrected_auditor_sha256'),
                 ('scripts/run_round20_layout.py','corrected_runner_sha256'),('qa/round20_stitch_diagnostic.json','diagnostic_sha256'),
                 ('qa/round20_independent_audit.log','original_failure_log_sha256')]:
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==revision[key],name
# Verify the independent function differs only in array construction and its
# explanatory docstring. No assertion, threshold or stitching formula is relaxed.
functions=[]
for name in ['scripts/check_round20.py','scripts/check_round20_layout.py']:
    tree=ast.parse((root/name).read_text(encoding='utf-8'))
    function=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='independent_tiles')
    if isinstance(function.body[0],ast.Expr) and isinstance(function.body[0].value,ast.Constant):function.body.pop(0)
    assignment=next(x for x in ast.walk(function) if isinstance(x,ast.Assign) and any(isinstance(y,ast.Name) and y.id=='tiles' for y in x.targets))
    assert assignment.value.func.attr==('array' if name.endswith('check_round20.py') else 'stack')
    assignment.value.func.attr='stack';functions.append(ast.dump(function,include_attributes=False))
assert functions[0]==functions[1]
assert twentyfirst['baseline_exactly_matches_frozen_reference'] and twentyfirst['inference_label_independence_verified']
assert twentyfirst['held_image_predictions_verified']==700*(2 if twentyfirst['repeat_gate']['repeat_teacher_partition'] else 1)
for verified in [twentieth,twentyfirst]:
    for name,value in verified['source_sha256'].items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value
for name,value in twentieth['checkpoint_sha256'].items():
    h=hashlib.sha256()
    with (root/'results/optimization_v20'/name).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    assert h.hexdigest()==value
for name,value in twentyfirst['checkpoints_sha256'].items():assert hashlib.sha256((root/'results/optimization_v21'/name).read_bytes()).hexdigest()==value
twentysecond=read(root/'results/optimization_v22/verification.json')
assert twentysecond['passed'] and not twentysecond['official_test_loaded'] and not twentysecond['adopt_candidate']
assert twentysecond['crossfit_training_rows_recomputed'] and twentysecond['selection_recomputed']
assert twentysecond['baseline_exactly_matches_frozen_reference'] and twentysecond['inference_label_independence_verified'] and twentysecond['independent_dense_masks']
partitions22=2 if twentysecond['repeat_gate']['repeat_teacher_partition'] else 1
assert twentysecond['held_image_predictions_verified']==2100*partitions22 and twentysecond['inner_candidate_image_predictions_verified']==4900*partitions22
assert len(twentysecond['checkpoints_sha256'])==30*partitions22
protocol22=read(root/'results/optimization_v22/input_protocol.json')
for name,value in {**protocol22['source_sha256'],**protocol22['dependency_sha256']}.items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value
for name,value in twentysecond['checkpoints_sha256'].items():assert hashlib.sha256((root/'results/optimization_v22'/name).read_bytes()).hexdigest()==value
twentythird=read(root/'results/optimization_v23/verification.json')
assert twentythird['passed'] and not twentythird['official_test_loaded']
assert twentythird['baseline_exactly_preserved'] and twentythird['label_independence_verified'] and twentythird['selection_refit_verified']
assert twentythird['independent_dense_masks'] and twentythird['normalizer_recomputed_from_original_AE_fit_normals_only']
partitions23=len(twentythird['primary'])//2
assert twentythird['held_image_predictions_verified']==3500*partitions23 and twentythird['inner_candidate_image_predictions_verified']==3500*partitions23
assert twentythird['fitting_image_predictions_verified']==14000*partitions23
protocol23=read(root/'results/optimization_v23/input_protocol.json')
repair23=root/'qa/round23_pre_metric_repair'
assert protocol23['pre_metric_repair']['scoring_function_ast_unchanged'] and protocol23['pre_metric_repair']['no_outer_results_before_repair']
assert protocol23['pre_metric_repair']['manifest_sha256']==hashlib.sha256((repair23/'manifest.json').read_bytes()).hexdigest()
for name,value in read(repair23/'manifest.json')['sha256'].items():assert hashlib.sha256((repair23/name).read_bytes()).hexdigest()==value
for name,value in {**protocol23['source_sha256'],**protocol23['dependency_sha256']}.items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value
for name,value in protocol23['checkpoint_sha256'].items():assert hashlib.sha256((root/'results'/name).read_bytes()).hexdigest()==value
bytes23=read(root/'qa/notebook_round23_bytes_verified.json')
assert bytes23['passed'] and bytes23['embedded_sources']==113 and bytes23['lf_and_crlf_cases_verified']==226
assert bytes23['notebook_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
layout=read(root/'qa/report_v23/layout_verification.json')
assert layout['passed'] and layout['visually_reviewed'] and not layout['pages_requiring_visual_review']
assert sorted(layout['pixel_identical_to_previously_inspected_pages']+layout['new_or_changed_pages_visually_inspected'])==list(range(1,layout['pages']+1))
report_path=root/'submission/AD_HW2_Report_唐懷毅_P77151087.docx'
assert layout['docx_sha256']==hashlib.sha256(report_path.read_bytes()).hexdigest()
assert layout['pdf_sha256']==hashlib.sha256((root/'qa/report_v23/report.pdf').read_bytes()).hexdigest()
for number,value in layout['page_png_sha256'].items():
    assert hashlib.sha256((root/f'qa/report_v23/page-{number}.png').read_bytes()).hexdigest()==value
archive = next(root.glob("AD_HW2_*.zip"))
with zipfile.ZipFile(archive) as bundle:
    assert bundle.testzip() is None
    for item in repair23.rglob('*'):
        if item.is_file():assert bundle.read(item.relative_to(root).as_posix())==item.read_bytes()
    assert "optimize_hw2.py" in bundle.namelist()
    assert "results/optimization_v2/test.json" in bundle.namelist()
    assert 'results/optimization_v3/test.json' in bundle.namelist()
    assert 'results/optimization_v4/test.json' in bundle.namelist()
    assert 'results/bottleneck_v5/verification.json' in bundle.namelist()
    assert 'results/optimization_v6/verification.json' in bundle.namelist()
    for name in sixth['source_sha256']:
        assert bundle.read(name)==(root/name).read_bytes()
    for name in seventh['source_sha256']:
        assert bundle.read(name)==(root/name).read_bytes()
    for name in eighth['source_sha256']:
        assert bundle.read(name)==(root/name).read_bytes()
    for name in ninth['source_sha256']:
        assert bundle.read(name)==(root/name).read_bytes()
    for name in tenth['source_sha256']:
        assert bundle.read(name)==(root/name).read_bytes()
    for name in eleventh['source_sha256']:
        assert bundle.read(name)==(root/name).read_bytes()
    for name in twelfth['source_sha256']:
        assert bundle.read(name)==(root/name).read_bytes()
    for name in thirteenth['source_sha256']:
        assert bundle.read(name)==(root/name).read_bytes()
    for name in fourteenth['source_sha256']:
        assert bundle.read(name)==(root/name).read_bytes()
    for name in fifteenth['source_sha256']:
        assert bundle.read(name)==(root/name).read_bytes()
    for name in sixteenth['source_sha256']:
        assert bundle.read(name)==(root/name).read_bytes()
    for name in seventeenth['source_sha256']:
        assert bundle.read(name)==(root/name).read_bytes()
    for item in (root/'reference/draem_official').iterdir():
        if item.is_file():assert bundle.read(item.relative_to(root).as_posix())==item.read_bytes()
    for item in (root/'results/optimization_v17').rglob('*.json'):
        assert bundle.read(item.relative_to(root).as_posix())==item.read_bytes()
    assert not any(name.startswith('results/optimization_v17/') and name.endswith(('.pt','.npy')) for name in bundle.namelist())
    for name in eighteenth['source_sha256']:
        assert bundle.read(name)==(root/name).read_bytes()
    for item in (root/'results/optimization_v18').rglob('*.json'):
        assert bundle.read(item.relative_to(root).as_posix())==item.read_bytes()
    assert not any(name.startswith('results/optimization_v18/') and name.endswith(('.pt','.npy')) for name in bundle.namelist())
    for name in nineteenth['source_sha256']:
        assert bundle.read(name)==(root/name).read_bytes()
    for item in (root/'results/optimization_v19').rglob('*.json'):
        assert bundle.read(item.relative_to(root).as_posix())==item.read_bytes()
    assert not any(name.startswith('results/optimization_v19/') and name.endswith(('.pt','.npy')) for name in bundle.namelist())
    for verified in [twentieth,twentyfirst,twentysecond,twentythird]:
        for name in verified['source_sha256']:assert bundle.read(name)==(root/name).read_bytes()
    for name in ['scripts/check_round20_layout.py','scripts/run_round20_layout.py','qa/round20_stitch_probe.py','qa/round20_independent_audit.log','qa/round20_stitch_diagnostic.json']:
        assert bundle.read(name)==(root/name).read_bytes()
    for directory in ['optimization_v20','optimization_v21','optimization_v22','optimization_v23']:
        for item in (root/'results'/directory).rglob('*'):
            if item.suffix in ('.json','.joblib'):assert bundle.read(item.relative_to(root).as_posix())==item.read_bytes()
    assert not any(name.startswith('results/optimization_v20/') and name.endswith(('.pt','.npy')) for name in bundle.namelist())
    for directory in ['roi_v6','overlap_v6','roi_residual_v6','patchkernel_v6','optimization_v6','optimization_v7','optimization_v8','optimization_v9','optimization_v10','optimization_v11','optimization_v12','optimization_v13','optimization_v14','optimization_v15','optimization_v16']:
        for evidence in (root/'results'/directory).rglob('*'):
            if evidence.suffix in ('.json','.pt','.npz'):
                assert bundle.read(evidence.relative_to(root).as_posix())==evidence.read_bytes()
    for name in fifth['source_sha256']:
        assert bundle.read(name) == (root / name).read_bytes()
    for name in frozen4['source_sha256']:
        assert bundle.read(name) == (root / name).read_bytes()
    for name in frozen3['source_sha256']:
        assert bundle.read(name) == (root / name).read_bytes()
    for name in frozen3['checkpoint_sha256']:
        assert bundle.read('results/' + name) == (root / 'results' / name).read_bytes()
    assert not any(name.startswith("data/") for name in bundle.namelist())
    assert bundle.read("AD_HW2.ipynb") == path.read_bytes()
    report = next((root / "submission").glob("*.docx"))
    assert bundle.read(report.name) == report.read_bytes()
    payload = {"notebook_cells": len(notebook.cells), "code_cells": code_count,
               "embedded_sources_verified": embedded_count, "archive_files": len(bundle.namelist()),
               "archive_MB": round(archive.stat().st_size / 1e6, 2), "test_f1_round2": metrics["f1"],
               "test_f1_round3": third['pixel_metrics']['f1'], 'image_f1_round3': third['image_metrics_separate']['f1'],
               'test_f1_round4': fourth['pixel_metrics']['f1'], 'image_f1_round4': fourth['image_metrics_separate']['f1'],
               'pixel_target_achieved': fourth['goal_achieved_pixel_f1_over_096'],
               'round5_validation_comparisons': fifth['comparisons'],
               'round5_adopted': False, 'official_test_evaluation_rounds': 4,
               'round6_adopted':False,'round6_dice_comparisons':sixth['dice_comparisons'],
               'round6_fold_isolation_verified':sixth['image_grouped_inner_outer_folds_verified'],
               'round7_adopted':False,'round7_augmentation_ablation':seventh['augmentation_ablation'],
               'round7_restored_predictions':seventh['restored_predictions_verified'],
               'round7_resolution_comparisons':{r['name']:r['held_out']['f1'] for r in seventh['experiments']},
               'round8_adopted':False,'round8_restored_predictions':eighth['restored_predictions_verified'],
               'round8_synthetic_pretraining':eighth['synthetic_pretraining'],
               'round8_matched_controls':eighth['matched_controls'],
               'round9_adopted':False,'round9_restored_predictions':ninth['restored_predictions_verified'],
               'round9_fold_encoders':ninth['fold_encoders_verified'],
               'round9_target_alignment_comparisons':ninth['experiments'],
               'round10_adopted':False,'round10_restored_predictions':tenth['restored_predictions_verified'],
               'round10_fold_encoders':tenth['fold_encoders_verified'],'round10_alignment_comparisons':tenth['experiments'],
               'round10_all_40_checkpoint_hashes_verified':True,'notebook_code_cells_unexecuted_verified':True,
               'round11_adopted':False,'round11_held_predictions_restored':eleventh['held_predictions_restored'],
               'round11_fitting_predictions_restored':eleventh['fitting_predictions_restored'],
               'round11_dropout_comparisons':eleventh['experiments'],
               'round11_all_40_checkpoint_hashes_verified':True,'round11_matched_rng_signatures':640,
               'round12_adopted':False,'round12_ae_count':8,
               'round12_held_predictions_restored':twelfth['held_predictions_restored'],
               'round12_fitting_predictions_restored':twelfth['fitting_predictions_restored'],
               'round12_ae_dropout_comparisons':twelfth['experiments'],
               'round12_all_8_checkpoint_hashes_verified':True,'round12_matched_minibatch_signatures':160,
               'round13_adopted':False,'round13_held_predictions_restored':3500,
               'round13_fitting_predictions_restored':14000,'round13_tta_comparisons':thirteenth['experiments'],
               'round13_fixed_checkpoint_hashes_verified':True,'round13_normal_reconstruction_records_restored':24,
               'round14_adopted':False,'round14_held_predictions_restored':1400,
               'round14_fitting_predictions_restored':5600,'round14_inner_predictions_restored':1400,
               'round14_unet_comparisons':fourteenth['experiments'],'round14_all_40_checkpoint_hashes_verified':True,
               'round14_inner_selection_and_normalization_verified':True,
               'round15_adopted':False,'round15_held_predictions_restored':fifteenth['held_predictions_restored'],
               'round15_fitting_predictions_restored':fifteenth['fitting_predictions_restored'],
               'round15_new_checkpoint_count':fifteenth['new_checkpoint_count'],'round15_unet_optimization_comparisons':fifteenth['experiments'],
               'round15_robustness_seed123_performed':fifteenth['robustness_seed123_performed'],
               'round15_checkpoint_and_inner_selection_verified':True,
               'round16_adopted':False,'round16_held_predictions_restored':sixteenth['held_predictions_restored'],
               'round16_fitting_predictions_restored':sixteenth['fitting_predictions_restored'],
               'round16_ellipse_comparisons':sixteenth['experiments'],
               'round16_checkpoint_and_inner_selection_verified':True,
               'round16_primary_improves_f1_both_splits':sixteenth['primary_improves_f1_both_splits'],
               'round16_primary_passes_unet_advance_gate':sixteenth['primary_passes_unet_advance_gate'],
               'latest_report_visual_review_verified':True,
               "frozen_hashes_verified": True, "search_counts_round2": [60, 96, 72],
               'round17_adopted':seventeenth['adopt_candidate'],
               'round17_joint_training_and_checkpoint_restoration_verified':True,
               'round17_comparisons':seventeenth['experiments'],
               'round17_neural_initializations':seventeenth['neural_initializations'],
               'round17_candidate_predictions_restored':seventeenth['candidate_predictions_restored'],
               'round17_synthetic_diagnosis':diagnosis17['results'],
               'round17_exact_folds_finite_weights_and_normal_mse_verified':True,
               'round17_exploratory_low_thresholds':expanded17['experiments'],
               'round18_adopted':eighteenth['adopt_candidate'],'round18_comparisons':eighteenth['experiments'],
               'round18_factor_comparisons':eighteenth['paired_factor_comparisons'],
               'round18_candidate_predictions_restored':eighteenth['candidate_predictions_restored'],
               'round18_neural_initializations':eighteenth['neural_initializations'],
               'round18_all_joint_checkpoints_and_matched_inputs_verified':True,
               'round19_adopted':nineteenth['adopt_candidate'],'round19_comparisons':nineteenth['experiments'],
               'round19_new_checkpoints_restored':nineteenth['new_checkpoints_restored'],
               'round19_matched_reference_rgb_and_targets_verified':True,
               'round19_candidate_predictions_verified':nineteenth['candidate_image_predictions_verified'],
               'round19_cross_color_synthetic_diagnosis':nineteenth['cross_color_synthetic_diagnosis'],
               'round20_adopted':twentieth['adopt_candidate'],'round20_comparisons':twentieth['experiments'],
               'round20_checkpoints_restored':twentieth['new_checkpoints_restored'],'round20_intervention_effects':twentieth['paired_intervention_effects'],
               'round21_adopted':twentyfirst['adopt_candidate'],'round21_comparisons':twentyfirst['experiments'],
               'round21_label_independence_and_cross_fitting_verified':True,'notebook_round21_source_bytes_verified':True,
               'round22_adopted':twentysecond['adopt_candidate'],'round22_comparisons':twentysecond['experiments'],
               'round22_restored_models':len(twentysecond['checkpoints_sha256']),'round22_held_predictions_verified':twentysecond['held_image_predictions_verified'],
               'round22_inner_predictions_verified':twentysecond['inner_candidate_image_predictions_verified'],'notebook_round23_source_bytes_verified':True,
               'round23_adopted':twentythird['adopt_candidate'],'round23_primary':twentythird['primary'],
               'round23_held_predictions_verified':twentythird['held_image_predictions_verified'],'round23_normalizer_and_fixed_weights_verified':True,
               "docx_pages_rendered":sum(line.startswith('PAGE ') for line in (root/'qa/report_v23/extracted.txt').read_text(encoding='utf-8').splitlines())}
(root / "qa/final_verification.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(json.dumps(payload, indent=2))
