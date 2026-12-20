"""Validation-only screen of DP-FedAvg communication-round counts."""
import argparse, csv, json, subprocess, sys
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parent)
p.add_argument('--rounds', type=int, nargs='+', default=[3, 5, 8])
p.add_argument('--seed', type=int, default=42)
p.add_argument('--device', choices=('auto','cpu','cuda'), default='auto')
a = p.parse_args()
root = a.project_root.resolve()
base = root / 'results_dp' / 'tuning_epsilon_8' / 'clip_0.5_lr_0.0005' / 'iid' / 'epsilon_8' / f'seed_{a.seed}'
rows=[]
for rounds in a.rounds:
    out = root / 'results_dp' / 'tuning_rounds' / f'rounds_{rounds}'
    run = out / 'iid' / 'epsilon_8' / f'seed_{a.seed}'
    metrics_path = run / 'metrics.json'
    if rounds == 5 and base.joinpath('metrics.json').is_file():
        m = json.loads(base.joinpath('metrics.json').read_text(encoding='utf-8'))
        source = 'reused completed validation-only 5-round finalist'
        checkpoint = str((base / 'model.pt').resolve())
    else:
        if not metrics_path.is_file():
            cmd=[sys.executable,'-u',str(root/'federated_dp.py'),
                 '--data-dir',str(root/'data/processed_grouped'),'--out-dir',str(out),
                 '--partition','iid','--epsilon','8','--seed',str(a.seed),
                 '--rounds',str(rounds),'--local-epochs','3','--batch-size','512',
                 '--learning-rate','0.0005','--max-grad-norm','0.5',
                 '--validation-only','--device',a.device]
            print(f'Starting {rounds}-round training; test split is not loaded',flush=True)
            subprocess.run(cmd,cwd=root,check=True)
        m=json.loads(metrics_path.read_text(encoding='utf-8'))
        source='validation-only DP training'
        checkpoint=str((run/'model.pt').resolve())
    v=m['validation_tuning']; row={'rounds':rounds,'local_epochs':3,'batch_size':512,
       'learning_rate':0.0005,'max_grad_norm':0.5,'epsilon_target':8,
       'epsilon_spent_max_client':m['privacy']['epsilon_spent_max_client'],
       'validation_macro_attack_recall':v['macro_attack_recall'],
       'validation_attack_recall':v['attack_recall'],'validation_fpr':v['fpr'],
       'threshold':v['threshold'],'source':source,'checkpoint':checkpoint}
    rows.append(row)
    print(f"{rounds} rounds: macro recall={v['macro_attack_recall']:.4f}, FPR={v['fpr']:.4f}, epsilon={row['epsilon_spent_max_client']:.4f}",flush=True)
best=max(rows,key=lambda r:(r['validation_macro_attack_recall'],-r['validation_fpr']))
report={'protocol':{'seed':a.seed,'epsilon':8,'validation_fpr_cap':0.10,
 'held_out_test_loaded_or_used':False,'local_epochs':3,'batch_size':512,
 'learning_rate':0.0005,'max_grad_norm':0.5},'runs':rows,'best_validation_config':best,
 'status':'single-seed validation screen; repeat a finalist across seeds before any test evaluation'}
out=root/'results_dp'/'tuning_rounds'; out.mkdir(parents=True,exist_ok=True)
(out/'rounds_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
with (out/'rounds_summary.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(f"Best validation setting: {best['rounds']} rounds, recall={best['validation_macro_attack_recall']:.4f}; saved {out/'rounds_summary.json'}",flush=True)
