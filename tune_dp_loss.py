"""Validation-only comparison of MSE and Smooth L1 DP reconstruction loss."""
import json, subprocess, sys
from pathlib import Path
root=Path(__file__).resolve().parent
baseline=root/'results_dp'/'tuning_epsilon_8'/'clip_0.5_lr_0.0005'/'iid'/'epsilon_8'/'seed_42'/'metrics.json'
if not baseline.is_file(): raise SystemExit(f'MSE finalist metrics not found: {baseline}')
base=json.loads(baseline.read_text(encoding='utf-8'))
settings=[('mse',None,base)]
out=root/'results_dp'/'tuning_loss'
run=out/'smooth_l1_beta_0.1'/'iid'/'epsilon_8'/'seed_42'
metrics_path=run/'metrics.json'
if not metrics_path.is_file():
 cmd=[sys.executable,'-u',str(root/'federated_dp.py'),
  '--data-dir',str(root/'data'/'processed_grouped'),'--out-dir',str(out/'smooth_l1_beta_0.1'),
  '--partition','iid','--epsilon','8','--seed','42','--rounds','5','--local-epochs','3',
  '--batch-size','512','--learning-rate','0.0005','--max-grad-norm','0.5',
  '--reconstruction-loss','smooth_l1','--smooth-l1-beta','0.1','--validation-only','--device','auto']
 print('Training Smooth L1 candidate; test split is not loaded',flush=True)
 subprocess.run(cmd,cwd=root,check=True)
robust=json.loads(metrics_path.read_text(encoding='utf-8'))
settings.append(('smooth_l1',0.1,robust))
rows=[]
for name,beta,m in settings:
 v=m['validation_tuning']; rows.append({'loss':name,'beta':beta,'seed':42,
  'rounds':5,'local_epochs':3,'batch_size':512,'learning_rate':0.0005,
  'max_grad_norm':0.5,'epsilon_spent_max_client':m['privacy']['epsilon_spent_max_client'],
  'validation_macro_attack_recall':v['macro_attack_recall'],
  'validation_attack_recall':v['attack_recall'],'validation_fpr':v['fpr'],
  'threshold':v['threshold'],'held_out_test_loaded_or_used':False})
best=max(rows,key=lambda r:r['validation_macro_attack_recall'])
report={'protocol':{'epsilon':8,'seed':42,'fpr_cap':0.10,'architecture':'68-64-32-16-32-64-68',
 'rounds':5,'local_epochs':3,'batch_size':512,'learning_rate':0.0005,'max_grad_norm':0.5,
 'held_out_test_loaded_or_used':False},'runs':rows,'best_validation_config':best,
 'status':'single-seed validation screen; repeat any finalist across seeds before test evaluation'}
out.mkdir(parents=True,exist_ok=True)
(out/'loss_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(f"Best validation objective: {best['loss']} beta={best['beta']}; macro recall={best['validation_macro_attack_recall']:.4f}",flush=True)
print(f"Saved {out/'loss_summary.json'}",flush=True)
