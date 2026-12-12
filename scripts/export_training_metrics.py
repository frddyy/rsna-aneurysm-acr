"""Rebuild aggregate training metrics from archived reports and fallback CSV."""
import argparse
import csv
import hashlib
import io
import math
import json
import statistics
import zipfile
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('epoch_archive', type=Path)
    parser.add_argument('paper_archive', type=Path)
    parser.add_argument('--output', type=Path, default=Path('results/training'))
    args = parser.parse_args()
    rows = {}
    with zipfile.ZipFile(args.epoch_archive) as epochs, zipfile.ZipFile(args.paper_archive) as paper:
        names = [n for n in epochs.namelist() if not n.startswith('__MACOSX/')]
        for n in names:
            if not n.endswith('_report.json'):
                continue
            r = json.loads(epochs.read(n))
            i = r['identity']
            k = (i['model'], i['fold'], i['epoch'])
            if k in rows:
                raise ValueError(f'Duplicate report: {k}')
            assert r['status'] == 'epoch_complete', k
            assert digest(epochs.read(n.replace('_report.json', '_checkpoint.pt'))) == r['checkpoint_sha256'], k
            rows[k] = dict(model=k[0], fold=k[1], epoch=k[2], checkpoint_sha256=r['checkpoint_sha256'], train_series=r['train_completed'], validation_series=r['validation_completed'], train_loss=r['mean_training_loss'], validation_loss=r['mean_validation_loss'], validation_aneurysm_auc=r['aneurysm_present_roc_auc'], validation_macro_auc=r['macro_roc_auc'], source='epoch_report')
        fallback = csv.DictReader(io.StringIO(paper.read('secondary/development_epoch_metrics.csv').decode()))
        for r in fallback:
            k = (r['model'], int(r['fold']), int(r['epoch']))
            fields = ['train_loss', 'validation_loss', 'validation_aneurysm_auc', 'validation_macro_auc']
            if k in rows:
                assert rows[k]['checkpoint_sha256'] == r['checkpoint_sha256'], k
                assert all(math.isclose(rows[k][f], float(r[f]), rel_tol=1e-12, abs_tol=1e-12) for f in fields), k
                continue
            matches = [n for n in names if '/'+k[0]+'-' in n and n.endswith(f'/fold{k[1]}_epoch{k[2]}_checkpoint.pt')]
            assert len(matches) == 1 and digest(epochs.read(matches[0])) == r['checkpoint_sha256'], k
            rows[k] = dict(model=k[0], fold=k[1], epoch=k[2], checkpoint_sha256=r['checkpoint_sha256'], train_series=int(r['train_series']), validation_series=int(r['validation_series']), **{f:float(r[f]) for f in fields}, source='archived_metrics_csv')
    models = ['volumetric_cnn', 'volumetric_transformer']
    assert set(rows) == {(m,f,e) for m in models for f in range(1,6) for e in range(1,4)}
    selected = []
    summary = []
    for m in models:
        for f in range(1,6):
            best = max((rows[m,f,e] for e in range(1,4)), key=lambda r:(r['validation_aneurysm_auc'], -r['epoch']))
            for e in range(1,4):
                rows[m,f,e]['selected'] = rows[m,f,e] is best
            selected.append({k:best[k] for k in ['model','fold','epoch','validation_aneurysm_auc','validation_macro_auc','checkpoint_sha256']})
        for e in range(1,4):
            group = [rows[m,f,e] for f in range(1,6)]
            s = dict(model=m, epoch=e, folds=5)
            for field in ['train_loss','validation_loss']:
                v = [r[field] for r in group]
                s[field+'_mean'] = statistics.mean(v)
                s[field+'_sample_sd'] = statistics.stdev(v)
            summary.append(s)
    args.output.mkdir(parents=True,exist_ok=True)
    for name, data in [('development_epoch_metrics.csv',[rows[k] for k in sorted(rows)]),('selected_fold_metrics.csv',selected),('development_loss_summary.csv',summary)]:
        with (args.output/name).open('w',newline='',encoding='utf-8') as f:
            writer = csv.DictWriter(f,fieldnames=list(data[0]))
            writer.writeheader();writer.writerows(data)
        print(f'{name}: {len(data)} rows')


if __name__ == '__main__':
    main()
