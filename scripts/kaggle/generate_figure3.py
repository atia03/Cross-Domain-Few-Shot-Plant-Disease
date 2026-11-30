"""Paper 1 reproducible figures: only Kaggle raw PlantDoc + frozen EXP05/08 records.

RUN FROM A KAGGLE NOTEBOOK CELL (or %run this file). No synthetic input pictures.
Requires:
  - Original PlantDoc Kaggle dataset mounted as an input
  - Original historical manifest PlantDoc_train_DEV_HOLDOUT_seed42.csv
  - Complete EXP05 episode_metrics.csv and audited split files
  - Complete EXP08 episode_metrics.csv and query_predictions.csv

FIRST RUN: produces three evidence-derived figures, with the photo figure stamped
REVIEW ONLY, plus auditable candidate and approval CSVs.
AFTER MANUAL VISUAL REVIEW: set matching rows in photo_pair_approvals.csv to
CONFIRMED_SAME_PHOTOGRAPH, include a reviewer name and rerun. Only then will the
final figure named fig_conflicting_photo_pairs.pdf be written.

Do not claim the pair's underlying biological diagnosis is known; labels are
recorded labels from an existing PlantDoc-derived dataset release.
"""
from __future__ import annotations
from pathlib import Path
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
import sys
import zipfile

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from scipy.fftpack import dct

ROOT = Path('/kaggle/working')
INPUT = Path('/kaggle/input')
OUT = ROOT / 'Paper1_Kaggle_Verifiable_Figures'
OUT.mkdir(parents=True, exist_ok=True)

# The two label combinations shown in the earlier, unverified screenshot.
# They are NOT treated as confirmed matches until reviewed from raw images.
REQUESTED_LABEL_PAIRS = [
    ('Tomato_Early_blight_leaf', 'Tomato_Septoria_leaf_spot'),
    ('Tomato_Septoria_leaf_spot', 'Tomato_leaf_bacterial_spot'),
]
EXPECTED_MACRO = {
    'target_logreg': [0.4074, 0.5446, 0.5891, 0.6401],
    'joint_logreg': [0.5365, 0.5950, 0.6269, 0.6584],
    'fixed_fusion': [0.4539, 0.5559, 0.5883, 0.6171],
}
EXPECTED_TRANSFER = {
    'benefit_pct': [20.53, 11.45, 8.75, 5.77],
    'harm_pct': [7.58, 5.72, 4.75, 3.52],
}
SHOTS = [1, 3, 5, 10]
plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'font.size': 9, 'axes.labelsize': 9,
                     'legend.fontsize': 8})


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def one_resource(filename, preferred_substring=None, zip_patterns=()):
    """Resolve a file by an explicit preferred Kaggle experiment and no guesswork."""
    directories = [p for p in (ROOT, INPUT) if p.exists()]
    matches = []
    for directory in directories:
        matches.extend(p for p in directory.rglob(filename) if p.is_file())
    if preferred_substring:
        m2 = [p for p in matches if preferred_substring.lower() in str(p).lower()]
        if m2:
            matches = m2
    if matches:
        matches.sort(key=lambda p: (0 if str(p).startswith(str(ROOT)) else 1, str(p)))
        selected = matches[0]
        print('Resolved', filename, '=>', selected)
        return selected
    for pattern in zip_patterns:
        archives = []
        for directory in directories:
            archives.extend(directory.rglob(pattern))
        for archive in sorted(archives):
            with zipfile.ZipFile(archive) as z:
                members = [m for m in z.namelist()
                           if Path(m).name == filename and not m.endswith('/')]
                if len(members) == 1:
                    folder = OUT / '_restored' / (preferred_substring or 'manifest')
                    folder.mkdir(parents=True, exist_ok=True)
                    destination = folder / filename
                    destination.write_bytes(z.read(members[0]))
                    print('Resolved', filename, 'from archive', archive)
                    return destination
    raise FileNotFoundError(
        f'Cannot find {filename}. Attach the original PlantDoc dataset, '
        'EXP05 and EXP08 full results, and master manifest to Kaggle Inputs. '
        'Do not replace the real evidence with made-up sample data.')


def phash(im):
    # Same 8x8/32x32 convention used by ImageHash phash.
    v = np.asarray(im.convert('L').resize((32, 32), Image.Resampling.LANCZOS),
                   dtype=np.float64)
    freq = dct(dct(v, axis=0), axis=1)
    top = freq[:8, :8]
    bits = (top > np.median(top)).flatten()
    return ''.join('1' if x else '0' for x in bits)


def dhash(im):
    # Same 8x8/9x8 convention used by ImageHash dhash.
    v = np.asarray(im.convert('L').resize((9, 8), Image.Resampling.LANCZOS))
    bits = (v[:, 1:] > v[:, :-1]).flatten()
    return ''.join('1' if x else '0' for x in bits)


def image_statistics(path):
    with Image.open(path) as f:
        rgb = ImageOps.exif_transpose(f).convert('RGB')
        width, height = rgb.size
        # Compare normalized decoded pixels, not merely filenames/bytes.
        pixel_hash = hashlib.sha256(rgb.tobytes()).hexdigest()
        return {'sha256': sha256_file(path), 'pixel_sha256': pixel_hash,
                'phash': phash(rgb), 'dhash': dhash(rgb),
                'width': width, 'height': height}


def resolve_image_paths(manifest):
    """Reconcile old Kaggle paths with the current mounted dataset without substitutions."""
    unresolved = []
    train_roots = []
    for base in (INPUT, ROOT):
        if base.exists():
            train_roots.extend(p for p in base.rglob('train') if p.is_dir())
    train_roots = sorted(set(train_roots))
    resolved = []
    for original in manifest.filepath.astype(str):
        p = Path(original)
        if p.is_file():
            resolved.append(p)
            continue
        if '/train/' not in original.replace('\\', '/'):
            unresolved.append(original)
            resolved.append(None)
            continue
        rel = original.replace('\\', '/').split('/train/', 1)[1]
        possibilities = [r / rel for r in train_roots]
        matches = [p for p in possibilities if p.is_file()]
        if len(matches) == 1:
            resolved.append(matches[0])
        else:
            unresolved.append(original)
            resolved.append(None)
    if unresolved:
        raise FileNotFoundError(
            f'{len(unresolved)} of {len(manifest)} original images missing '
            f'or ambiguous; first two: {unresolved[:2]}\n'
            'Attach the dataset nirmalsankalana/plantdoc-dataset '
            'to this Kaggle notebook; do not reconstruct images from screenshots.')
    return resolved


def load_manifest_and_raw_photo_metadata():
    p = one_resource(
        'PlantDoc_train_DEV_HOLDOUT_seed42.csv',
        zip_patterns=('Paper1_FINAL_MASTER_EVIDENCE*.zip',))
    df = pd.read_csv(p)
    assert {'filepath', 'class_name', 'split'}.issubset(df.columns)
    assert df.shape[0] == 2670
    assert df.split.value_counts().to_dict() == {'development': 1868, 'holdout': 802}
    assert df.filepath.is_unique
    paths = resolve_image_paths(df)
    print('Reading and fingerprinting all 2,670 ORIGINAL Kaggle photographs ...')
    rows = []
    for i, ((_, rec), path) in enumerate(zip(df.iterrows(), paths), 1):
        stats = image_statistics(path)
        rows.append({'original_filepath': str(rec.filepath), 'resolved_filepath': str(path),
                     'class_name': str(rec.class_name), 'split': str(rec.split), **stats})
        if i % 500 == 0:
            print(f'  Image fingerprints: {i}/2670')
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'original_image_file_hash_manifest.csv', index=False)
    return table, p


def candidate_pairs(table):
    index = defaultdict(list)
    for r in table.to_dict('records'):
        index[(r['phash'], r['dhash'])].append(r)
    matched = []
    for group in index.values():
        dev = [r for r in group if r['split'] == 'development']
        hold = [r for r in group if r['split'] == 'holdout']
        for a in dev:
            for b in hold:
                if a['class_name'] != b['class_name']:
                    pair_id = hashlib.sha256(
                        (a['sha256'] + '|' + b['sha256']).encode()).hexdigest()[:16]
                    matched.append({
                        'pair_id': pair_id,
                        'development_record': a['original_filepath'],
                        'holdout_record': b['original_filepath'],
                        'development_image_file': a['resolved_filepath'],
                        'holdout_image_file': b['resolved_filepath'],
                        'development_label': a['class_name'],
                        'holdout_label': b['class_name'],
                        'development_sha256': a['sha256'],
                        'holdout_sha256': b['sha256'],
                        'same_decoded_pixels': bool(a['pixel_sha256'] == b['pixel_sha256']),
                        'phash_equal': True, 'dhash_equal': True,
                    })
    result = pd.DataFrame(matched)
    if result.empty:
        raise RuntimeError(
            'No cross-partition conflicting-label candidates with '
            'identical pHash/dHash were found. Check raw dataset version '
            'and the recorded manifest. Do not use the old screenshot.')
    result = result.sort_values(
        ['development_label', 'holdout_label',
         'development_record', 'holdout_record']).drop_duplicates('pair_id')
    result.to_csv(OUT / 'all_cross_partition_hash_match_candidates.csv', index=False)
    selected = []
    for dev_label, hold_label in REQUESTED_LABEL_PAIRS:
        part = result.loc[(result.development_label == dev_label)
                          & (result.holdout_label == hold_label)]
        if len(part) == 0:
            raise RuntimeError(
                f'Expected pair {dev_label} / {hold_label} absent. '
                'Inspect all_cross_partition_hash_match_candidates.csv; '
                'do not silently swap in a different photograph.')
        selected.append(part.iloc[0].to_dict())
    return pd.DataFrame(selected)


def ensure_approval_file(selected):
    file = OUT / 'photo_pair_approvals.csv'
    if not file.exists():
        pending = selected[['pair_id', 'development_label', 'holdout_label',
                            'development_sha256', 'holdout_sha256']].copy()
        pending['decision'] = 'PENDING'
        pending['reviewer'] = ''
        pending['review_note'] = ''
        pending.to_csv(file, index=False)
        print('Created approval sheet:', file)
    approved = pd.read_csv(file).fillna('')
    lookup = approved.set_index('pair_id')
    ok = True
    for r in selected.to_dict('records'):
        k = r['pair_id']
        if k not in lookup.index:
            raise RuntimeError('New raw-image pair found; delete the stale approvals CSV and review anew.')
        old = lookup.loc[k]
        if old['development_sha256'] != r['development_sha256'] or old['holdout_sha256'] != r['holdout_sha256']:
            raise RuntimeError('Original image hash changed since manual review. Stop and investigate.')
        if old['decision'] != 'CONFIRMED_SAME_PHOTOGRAPH' or not str(old['reviewer']).strip():
            ok = False
    return ok, file


def make_pair_figure(selected, approved):
    fig, axs = plt.subplots(2, 2, figsize=(7.5, 5.3))
    for i, r in enumerate(selected.to_dict('records')):
        for j, side in enumerate(('development', 'holdout')):
            path = Path(r[f'{side}_image_file'])
            with Image.open(path) as f:
                im = ImageOps.exif_transpose(f).convert('RGB')
                axs[i, j].imshow(im)
            axs[i, j].set_xticks([])
            axs[i, j].set_yticks([])
            label = r[f'{side}_label'].replace('_', ' ')
            axs[i, j].set_title(f'{side.title()}: {label}', fontsize=8.8, loc='left')
            for s in axs[i, j].spines.values():
                s.set_visible(False)
        axs[i, 0].set_ylabel('Pair ' + r['pair_id'][:6], fontsize=8)
    if not approved:
        fig.text(0.5, 0.50, 'REVIEW ONLY — NOT FOR SUBMISSION',
                 ha='center', va='center', fontsize=14,
                 weight='bold', alpha=.8,
                 bbox=dict(boxstyle='round,pad=.4', facecolor='white', alpha=.8))
    fig.tight_layout(pad=.7, w_pad=.7, h_pad=1)
    path = OUT / ('fig_conflicting_photo_pairs.pdf' if approved
                  else 'fig_conflicting_photo_pairs_REVIEW_ONLY.pdf')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    return path


def validate_episode_keys(df, models):
    need = {'split_seed', 'episode_seed', 'shots', 'model', 'macro_f1'}
    assert need.issubset(df.columns), f'Missing metrics columns: {need-set(df.columns)}'
    for model in models:
        d = df.loc[df.model == model]
        assert len(d) == 240, (model, len(d))
        assert d[['split_seed', 'episode_seed', 'shots']].drop_duplicates().shape[0] == 240
        assert set(d.split_seed) == {42, 43, 44}
        assert set(d.episode_seed) == set(range(2001, 2021))
        assert set(d.shots) == set(SHOTS)


def metrics_and_transitions():
    p05 = one_resource('episode_metrics.csv', preferred_substring='EXP05',
                       zip_patterns=('Paper1_EXP05_full_Results.zip',))
    p08 = one_resource('episode_metrics.csv', preferred_substring='EXP08',
                       zip_patterns=('Paper1_EXP08_PNSI_full.zip',))
    pp = one_resource('query_predictions.csv', preferred_substring='EXP08',
                      zip_patterns=('Paper1_EXP08_PNSI_full.zip',))
    old = pd.read_csv(p05)
    new = pd.read_csv(p08)
    preds = pd.read_csv(pp)
    validate_episode_keys(old, ['fixed_fusion', 'target_logreg', 'joint_logreg'])
    validate_episode_keys(new, ['target_logreg', 'joint_logreg'])
    assert len(preds) == 240 * 302
    key = ['split_seed', 'episode_seed', 'shots']
    assert preds.groupby(key).size().eq(302).all()
    assert {'true_class', 'pred_target_logreg', 'pred_joint_logreg',
            'query_group_id'}.issubset(preds.columns)
    rates = []
    for (split_seed, ep_seed, shot), d in preds.groupby(key):
        y = d.true_class.to_numpy()
        t = d.pred_target_logreg.to_numpy()
        j = d.pred_joint_logreg.to_numpy()
        assert d.query_group_id.nunique() == 302
        benefit = float(((t != y) & (j == y)).mean() * 100)
        harm = float(((t == y) & (j != y)).mean() * 100)
        rates.append({'split_seed': split_seed, 'episode_seed': ep_seed,
                      'shots': shot, 'benefit_pct': benefit,
                      'harm_pct': harm, 'net_gain_pp': benefit-harm})
    rates = pd.DataFrame(rates)
    rates.to_csv(OUT / 'benefit_harm_recomputed_from_EXP08_predictions.csv', index=False)
    summarized = rates.groupby('shots')[['benefit_pct', 'harm_pct', 'net_gain_pp']].mean().loc[SHOTS]
    for col, expected in EXPECTED_TRANSFER.items():
        if not np.allclose(summarized[col].to_numpy(), np.array(expected), atol=.16):
            raise RuntimeError(f'Recomputed {col} differs materially from manuscript: '
                               f'{summarized[col].to_dict()} vs {expected}. STOP and investigate.')
    means = {}
    for model, m in [('joint_logreg', new), ('target_logreg', new), ('fixed_fusion', old)]:
        row = m.loc[m.model == model].groupby('shots').macro_f1.mean().loc[SHOTS]
        if not np.allclose(row.to_numpy(), EXPECTED_MACRO[model], atol=.00008):
            raise RuntimeError(f'{model} metrics do not reproduce reported means: {row.to_dict()}')
        means[model] = row.to_numpy()
    # Check the overlapping baselines really agree between independent experiment archives.
    both = old.loc[old.model.isin(['joint_logreg', 'target_logreg']), key+['model', 'macro_f1']].merge(
        new.loc[new.model.isin(['joint_logreg', 'target_logreg']), key+['model', 'macro_f1']],
        on=key+['model'], suffixes=('_EXP05', '_EXP08'), validate='one_to_one')
    assert len(both) == 480
    assert np.allclose(both.macro_f1_EXP05, both.macro_f1_EXP08, atol=1e-8, rtol=0)
    pd.DataFrame({'shots': SHOTS, **means,
                  'benefit_pct': summarized.benefit_pct.to_numpy(),
                  'harm_pct': summarized.harm_pct.to_numpy(),
                  'net_gain_pp': summarized.net_gain_pp.to_numpy()}).to_csv(
                      OUT / 'figure_values_recomputed.csv', index=False)
    return means, summarized, [p05, p08, pp]


def make_results_figure(means, transitions):
    x = np.asarray(SHOTS)
    fig, (a,b) = plt.subplots(1, 2, figsize=(10, 3.2),
                             gridspec_kw={'width_ratios':[1,1]})
    for model, label, style in [('joint_logreg','Source + target logistic','o-'),
                                ('target_logreg','Target-only logistic','s--'),
                                ('fixed_fusion','Fixed prototype fusion','^:')]:
        a.plot(x, means[model], style, lw=1.7, ms=5, label=label)
    a.set_xticks(x); a.set_ylim(.35,.7)
    a.set_xlabel('Target examples per class'); a.set_ylabel('Mean macro-F1')
    a.set_title('(a) Frozen DINOv2 classifiers', loc='left')
    a.grid(alpha=.18); a.legend(frameon=False, fontsize=7.2)
    for name, label, style in [('benefit_pct','Corrected errors','o-'),
                               ('harm_pct','New errors','s--'),
                               ('net_gain_pp','Net accuracy gain','^:')]:
        b.plot(x, transitions[name].to_numpy(), style, lw=1.7, ms=5, label=label)
    b.set_xticks(x); b.set_ylim(0,24)
    b.set_xlabel('Target examples per class')
    b.set_ylabel('Percentage / percentage points')
    b.set_title('(b) Paired source-induced transitions', loc='left')
    b.grid(alpha=.18); b.legend(frameon=False, fontsize=7.2)
    fig.tight_layout(w_pad=2)
    fig.savefig(OUT / 'fig_main_effects.pdf', bbox_inches='tight')
    plt.close(fig)


def make_protocol_figure(manifest, splits):
    count = len(manifest)
    n_dev = (manifest.split == 'development').sum()
    n_hold = (manifest.split == 'holdout').sum()
    eligible = pd.read_csv(splits[42]); assert len(eligible) == 1580
    n_classes = eligible.class_id.nunique(); assert n_classes == 27
    assert set(eligible.role) == {'support_pool', 'query'}
    sp = eligible.loc[eligible.role == 'support_pool', 'group_id'].nunique()
    sq = eligible.loc[eligible.role == 'query', 'group_id'].nunique()
    assert (sp,sq) == (1204,302)
    for seed, path in splits.items():
        d = pd.read_csv(path)
        assert len(d) == 1580 and d.class_id.nunique() == 27
        assert set(d.loc[d.role=='support_pool', 'group_id']).isdisjoint(
                   set(d.loc[d.role=='query','group_id']))
    fig, ax = plt.subplots(figsize=(7.3, 3.2))
    ax.axis('off')
    lines = [
        ('Recorded PlantDoc-derived image inventory', f'{count} records: {n_dev} development; {n_hold} historical holdout'),
        ('Integrity screening', 'File hashes + perceptual-hash candidates + manual adjudication'),
        ('Conservative family-disjoint development evaluation', f'{n_classes} classes; {sp} support families; {sq} query families'),
        ('Matched source-prior comparison', '3 splits × 20 seeds × 4 budgets = 240 configurations'),
        ('Reported outcomes', 'Macro-F1 and prediction-level beneficial / harmful changes'),
    ]
    for i, (title, sub) in enumerate(lines):
        y = .87-i*.195
        ax.text(.5,y,title,ha='center',va='center',fontsize=10.7,weight='bold',transform=ax.transAxes,
                bbox=dict(boxstyle='round,pad=.42',facecolor='#f1f3f6',edgecolor='#555'))
        ax.text(.5,y-.065,sub,ha='center',va='center',fontsize=8.4,transform=ax.transAxes)
        if i < len(lines)-1:
            ax.annotate('',xy=(.5,y-.165),xytext=(.5,y-.125),xycoords='axes fraction',
                        arrowprops={'arrowstyle':'->','lw':1})
    fig.savefig(OUT / 'fig_protocol.pdf', bbox_inches='tight')
    plt.close(fig)


def package_files(approved, input_manifest, metric_paths, split_paths, raw_image_manifest):
    report = {
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'origin': 'Original raw Kaggle PlantDoc photographs, original split manifest, frozen EXP05/EXP08 prediction CSVs',
        'photograph_source': 'PlantDoc-derived Kaggle dataset; publisher/reuse license must be checked separately',
        'photograph_figure_approved_by_user': bool(approved),
        'photo_reviewer_required': not approved,
        'not_a_biological_diagnosis': True,
        'figures_from_AI_image_generation': False,
        'development_evaluation_only': True,
        'source_files': {str(p): sha256_file(p) for p in [input_manifest, *metric_paths, *split_paths.values()]},
        'manifest_path': str(raw_image_manifest),
        'scientific_claim': 'No independent external test; duplicates screened non-exhaustively',
        'figure_to_latex_mapping': {
            'fig_main_effects.pdf': 'Evidence-backed Macro-F1 and corrections/harms',
            'fig_protocol.pdf': 'Counts checked from split CSV and original manifest',
            'fig_conflicting_photo_pairs.pdf': 'Only when two original raw image pairs are manually approved',
        },
    }
    (OUT / 'PROVENANCE_REPORT.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    zip_name = ('Paper1_Kaggle_Figures_VERIFIED.zip' if approved
                else 'Paper1_Kaggle_Figures_PENDING_PHOTO_REVIEW.zip')
    destination = ROOT / zip_name
    with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.iterdir()):
            if p.is_file() and not p.name.startswith('old_'):
                z.write(p, p.name)
    with zipfile.ZipFile(destination) as z:
        assert z.testzip() is None
    return destination


def main():
    print('='*72)
    print('PAPER 1 — REPRODUCIBLE FIGURES FROM ORIGINAL KAGGLE EVIDENCE')
    print('='*72)
    manifest, manifest_file = load_manifest_and_raw_photo_metadata()
    selected = candidate_pairs(manifest)
    selected.to_csv(OUT / 'selected_original_photo_pairs.csv', index=False)
    approved, approvals = ensure_approval_file(selected)
    pair_fig = make_pair_figure(selected, approved)
    print('Original image pair preview:', pair_fig)
    print('Photo approvals recorded:', approved)

    means, transitions, metric_paths = metrics_and_transitions()
    make_results_figure(means, transitions)
    split_paths = {s: one_resource(f'EXP05_split_seed_{s}.csv', preferred_substring='EXP05',
                                   zip_patterns=('Paper1_EXP05_full_Results.zip',))
                   for s in [42,43,44]}
    make_protocol_figure(manifest, split_paths)
    package = package_files(approved, manifest_file, metric_paths,
                            split_paths, OUT / 'original_image_file_hash_manifest.csv')
    print('\nRESULTS SUMMARY (recomputed, not copied from manuscript):')
    print(pd.read_csv(OUT / 'figure_values_recomputed.csv').round(4).to_string(index=False))
    print('\nOriginal files for both candidate pairings:')
    for r in selected.to_dict('records'):
        print(r['pair_id'], r['development_image_file'], '\n  versus', r['holdout_image_file'])
    print('\nPACKAGE:', package)
    if not approved:
        print('STOP: Photo figure remains REVIEW ONLY. Inspect the two original pairs,')
        print('then manually approve them in photo_pair_approvals.csv and rerun.')
    try:
        from IPython.display import FileLink, display
        display(FileLink(str(package)))
        display(FileLink(str(approvals)))
    except ImportError:
        pass

if __name__ == '__main__':
    main()
