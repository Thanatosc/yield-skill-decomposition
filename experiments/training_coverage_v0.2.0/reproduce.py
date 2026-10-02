"""Portable, analysis-only replay. No model or trend fitting is performed."""
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
KEY = ['dataset', 'model', 'candidate']
BASE = ROOT / 'artifacts/training_availability_20261002'
GRID = ROOT / 'artifacts/training_availability_robustness_20261002'
GLOBAL = ROOT / 'artifacts/trend_estimator_20261002'


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read(p):
    if p.suffix == '.gz':
        with gzip.open(p, 'rt', encoding='utf-8') as f:
            return json.load(f)
    return json.loads(p.read_text(encoding='utf-8'))


def verify_manifest():
    rows = list(csv.DictReader((ROOT / 'MANIFEST.csv').open(encoding='utf-8', newline='')))
    for row in rows:
        p = (ROOT / row['path']).resolve()
        assert p.is_relative_to(ROOT) and p.is_file(), row['path']
        assert p.stat().st_size == int(row['bytes']) and digest(p) == row['sha256'], row['path']
    return len(rows)


def selected(candidate, u):
    """Rebuild the specified mask without importing the fitting implementation."""
    n = len(candidate)
    if u['mechanism'] == 'full':
        return candidate
    seed_text = f"{u['dataset']}|{u['test_year']}|{u['mechanism']}|{u['mask_seed']}"
    seed = int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8], 'little')
    rng = np.random.default_rng(seed)
    if u['mechanism'] == 'random_rows':
        order = rng.permutation(n)
    else:
        column = 'county_fips' if u['mechanism'] == 'county_history' else 'year'
        values = candidate[column].to_numpy()
        groups = np.sort(np.unique(values))
        groups = groups[rng.permutation(len(groups))]
        order = np.concatenate([rng.permutation(np.flatnonzero(values == g)) for g in groups])
    return candidate.iloc[np.sort(order[:math.floor(n * u['retained_fraction'])])]


def collect():
    panel_path = ROOT / 'yield-skill-decomposition/data/processed/phase2/phase2_observed_panel.csv'
    cfg = read(BASE / 'protocol.json')
    assert digest(panel_path).upper() == cfg['panel_sha256']
    panel = pd.read_csv(panel_path, dtype={'row_id': str, 'county_fips': str})
    panels = {f'{s.lower()}_{c}': g.sort_values('row_id').reset_index(drop=True)
              for (s, c), g in panel.groupby(['state_alpha', 'crop'])}
    metrics = []
    grid = read(GRID / 'protocol.json')['parameter_grid']
    base_hashes = pd.read_csv(BASE/'analysis/checkpoint_sha256.csv').set_index('unit').sha256.to_dict()
    files = sorted((GLOBAL / 'checkpoints').glob('*.json.gz'))
    assert len(files) == 1860
    expected = {f'{d}__y{y}__{m}__r{int(f*100)}__s{s}.json.gz'
                for d in cfg['datasets'] for y in cfg['test_years']
                for m, f, s in [('full', 1, 0)] + [(m, f, s) for f in cfg['retained_fractions']
                    for m in cfg['mask_mechanisms'] for s in cfg['mask_seeds']]}
    assert {p.name for p in files} == expected
    for index, p in enumerate(files):
        a = read(p)
        prior_path = GRID / 'checkpoints' / p.name
        old = read(prior_path)
        assert a['prior_checkpoint_sha256'] == digest(prior_path)
        assert old['prior_checkpoint_sha256'] == base_hashes[a['unit']['id']]
        u = a['unit']
        assert u == old['unit']
        frame = panels[u['dataset']]
        eligible = frame[frame.year.between(2000, u['test_year']-1)].reset_index(drop=True)
        train = selected(eligible, u)
        test = frame[frame.year == u['test_year']].reset_index(drop=True)
        assert len(train) == math.floor(len(eligible)*u['retained_fraction'])
        assert train.year.max() < test.year.min()
        assert a['train_row_ids'] == old['train_row_ids'] == train.row_id.tolist()
        assert a['test_row_ids'] == old['test_row_ids'] == test.row_id.tolist()
        truth = test['yield'].to_numpy()
        for checkpoint in [a, old]:
            assert np.array_equal(checkpoint['yield'], truth)
        assert len(a['outputs']) == 6 and len(old['outputs']) == 12
        condition = 'full' if u['mechanism'] == 'full' else f"{u['mechanism']}_{int(u['retained_fraction']*100)}"
        tags = dict(dataset=u['dataset'], test_year=u['test_year'], condition=condition, mask_seed=u['mask_seed'])
        for model, candidates in grid.items():
            for candidate, params in enumerate(candidates):
                assert a['outputs'][f'{model}__c{candidate}']['parameters'] == params
                for variant, item in [('raw', old['outputs'][f'{model}__c{candidate}__raw']),
                    ('county', old['outputs'][f'{model}__c{candidate}__detrended']),
                    ('global', a['outputs'][f'{model}__c{candidate}'])]:
                    pred = np.asarray(item['prediction'])
                    assert pred.shape == truth.shape and np.isfinite(pred).all()
                    loss = np.square(pred-truth)
                    assert np.isclose(loss.mean(), item['mse'], atol=1e-10, rtol=1e-12)
                    metrics.append({**tags, 'model': model, 'candidate': candidate, 'variant': variant,
                                    'n': len(truth), 'sse': float(loss.sum()), 'mse': float(loss.mean())})
        if (index+1) % 300 == 0:
            print(f'Checked {index+1}/1860 mask plans and prediction records', flush=True)
    return pd.DataFrame(metrics)


def summarize(df):
    cfg = read(GLOBAL / 'protocol.json')
    years = np.asarray(cfg['test_years'])
    n_years, b = len(years), cfg['bootstrap_replicates']
    rng = np.random.default_rng(cfg['bootstrap_seed'])
    iid = rng.multinomial(n_years, np.full(n_years, 1/n_years), size=b)
    length = cfg['year_block_length']
    starts = rng.integers(n_years, size=(b, math.ceil(n_years/length)))
    picks = ((starts[:, :, None] + np.arange(length)) % n_years).reshape(b, -1)[:, :n_years]
    block = np.zeros((b, n_years), int)
    np.add.at(block, (np.repeat(np.arange(b), n_years), picks.ravel()), 1)
    def interval(value, counts):
        output = {}
        for label, weights in [('year_iid', iid), ('year_block3', block)]:
            lo, hi = np.quantile((weights @ value)/(weights @ counts), [.025, .975])
            output.update({label+'_lower95': float(lo), label+'_upper95': float(hi),
                           label+'_excludes_zero': bool(lo > 0 or hi < 0)})
        return output
    # Use recomputed original-parameter full-history raw errors as normalizers.
    fixed = read(GRID / 'protocol.json')['reuse_base_candidate_indices']
    full = df[(df.condition == 'full') & (df.variant == 'raw')]
    scale = {}
    for (dataset, model), g in full.groupby(['dataset', 'model']):
        g = g[g.candidate == fixed[model]]
        scale[(dataset, model)] = float(g.sse.sum()/g.n.sum())
    conditions = ['full'] + [f'{m}_{p}' for p in [50, 80]
                            for m in ['random_rows', 'county_history', 'year_history']]
    grouped = df.groupby(KEY+['condition', 'test_year', 'variant']).agg(sse=('sse', 'mean'), n=('n', 'first')).reset_index()
    estimates, contrasts, differences = [], [], []
    for ident, g in grouped.groupby(KEY):
        tags = dict(zip(KEY, ident))
        denominator = scale[ident[:2]]
        values = {v: g[g.variant == v].pivot(index='test_year', columns='condition', values='sse').loc[years, conditions].to_numpy()
                  for v in ['raw', 'county', 'global']}
        counts = g.groupby('test_year').n.first().loc[years].to_numpy()
        interactions = {}
        for variant in ['county', 'global']:
            delta = values[variant] - values['raw']
            interactions[variant] = {}
            for j, condition in enumerate(conditions):
                estimates.append({**tags, 'variant': variant, 'condition': condition,
                    'raw_mse': float(values['raw'][:, j].sum()/counts.sum()),
                    'detrended_mse': float(values[variant][:, j].sum()/counts.sum()),
                    'delta': float(delta[:, j].sum()/counts.sum()), 'fixed_scale': denominator,
                    **interval(delta[:, j], counts)})
            for fraction in [.5, .8]:
                ri = conditions.index(f'random_rows_{int(fraction*100)}')
                for mechanism in ['county_history', 'year_history']:
                    ci = conditions.index(f'{mechanism}_{int(fraction*100)}')
                    interaction = delta[:, ci]-delta[:, ri]
                    interactions[variant][(fraction, mechanism)] = interaction
                    rd, cd = float(delta[:, ri].sum()/counts.sum()), float(delta[:, ci].sum()/counts.sum())
                    point = float(interaction.sum()/counts.sum())
                    contrasts.append({**tags, 'variant': variant, 'retained_fraction': fraction, 'mechanism': mechanism,
                        'random_delta': rd, 'concentrated_delta': cd, 'interaction': point, 'opposite_sign': rd*cd < 0,
                        'fixed_scale': denominator, 'interaction_pct': 100*point/denominator, **interval(interaction, counts)})
        for (fraction, mechanism), global_i in interactions['global'].items():
            county_i = interactions['county'][(fraction, mechanism)]
            cp, gp = float(county_i.sum()/counts.sum()), float(global_i.sum()/counts.sum())
            differences.append({**tags, 'retained_fraction': fraction, 'mechanism': mechanism,
                'county_interaction': cp, 'global_interaction': gp, 'difference': gp-cp,
                'same_direction': gp*cp > 0, 'global_smaller_absolute': abs(gp) < abs(cp),
                'fixed_scale': denominator, 'difference_pct': 100*(gp-cp)/denominator,
                **interval(global_i-county_i, counts)})
    return {'fold_metrics.csv': df, 'condition_estimates.csv': pd.DataFrame(estimates),
            'mechanism_contrasts.csv': pd.DataFrame(contrasts),
            'paired_estimator_differences.csv': pd.DataFrame(differences)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='reproduced', help='New directory within this extracted package')
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to(ROOT) or output.exists():
        raise SystemExit('Output must be a new directory inside the extracted package.')
    files = verify_manifest()
    results = summarize(collect())
    sort_keys = {'fold_metrics.csv': KEY+['condition', 'test_year', 'mask_seed', 'variant'],
                 'condition_estimates.csv': KEY+['variant', 'condition'],
                 'mechanism_contrasts.csv': KEY+['variant', 'retained_fraction', 'mechanism'],
                 'paired_estimator_differences.csv': KEY+['retained_fraction', 'mechanism']}
    checks = []
    output.mkdir()
    for name, actual in results.items():
        if name == 'fold_metrics.csv':
            actual.to_csv(output/name,index=False,float_format='%.12g')
            checks.append({'file':name,'rows':len(actual),'columns':len(actual.columns),'status':'RECOMPUTED_FROM_CHECKPOINTS'})
            continue
        expected = pd.read_csv(GLOBAL / 'analysis' / name)
        order = sort_keys[name]
        actual = actual.sort_values(order).reset_index(drop=True)[expected.columns]
        expected = expected.sort_values(order).reset_index(drop=True)
        assert actual.shape == expected.shape
        for column in expected:
            if pd.api.types.is_numeric_dtype(expected[column]) and not pd.api.types.is_bool_dtype(expected[column]):
                assert np.allclose(actual[column], expected[column], atol=1e-8, rtol=1e-9), (name, column)
            else:
                assert actual[column].equals(expected[column]), (name, column)
        actual.to_csv(output / name, index=False, float_format='%.12g')
        checks.append({'file': name, 'rows': len(actual), 'columns': len(actual.columns), 'status': 'PASS'})
    est, con, dif = results['condition_estimates.csv'], results['mechanism_contrasts.csv'], results['paired_estimator_differences.csv']
    assert dif.global_smaller_absolute.sum() == 88 and dif.year_block3_excludes_zero.sum() == 56
    assert con.groupby('variant').opposite_sign.sum().to_dict() == {'county': 26, 'global': 13}
    pivot = est.pivot(index=KEY+['condition'], columns='variant', values='detrended_mse')
    assert (pivot['global'] < pivot['county']).sum() == 75
    report = {'status': 'PASS', 'manifest_files_verified': files, 'mask_plans_verified': 1860,
              'fixed_grid_outputs_checked': 33480, 'tables': checks, 'new_model_fits': 0,
              'training_reproduction': 'Not performed; compact original scientific functions and an unrefitted execution adapter supplied',
              'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
              'comparison_tolerance': {'atol': 1e-8, 'rtol': 1e-9}}
    (output / 'reproduction_report.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
