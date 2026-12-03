"""Controlled CLIP inputs and a training-only token-budget policy for H1."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from prepare_splits import load_training_metadata, sha256

FIELDS = (('TECHNIQUE', 'Technique'), ('TYPE', 'Type'), ('DATE', 'Date'), ('SCHOOL', 'School'))
MODES = ('comment_only', 'comment_metadata')
CONTEXT = 77


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def clip_tokenizer():
    from clip.simple_tokenizer import SimpleTokenizer
    return SimpleTokenizer()


def tokenizer_identity(tokenizer):
    return digest({'encoder': sorted(tokenizer.encoder.items()),
                   'merges': sorted((list(pair), rank) for pair, rank in tokenizer.bpe_ranks.items())})


def clean_value(value):
    if value is None or isinstance(value, float) and math.isnan(value):
        return 'missing', True
    text = ' '.join(str(value).split())
    missing = text.casefold() in {'', '-', '?', 'n/a', 'na', 'none', 'nan', 'unknown'}
    return ('missing' if missing else text), missing


def encode_content(tokenizer, text):
    tokens = tokenizer.encode(text)
    special = {tokenizer.encoder['<|startoftext|>'], tokenizer.encoder['<|endoftext|>']}
    if any(token in special for token in tokens):
        raise ValueError('Literal CLIP special tokens are not allowed inside input fields.')
    return tokens


def percentile(values, q):
    values = sorted(values)
    if not values:
        raise ValueError('Cannot calibrate on empty training data.')
    return values[max(0, math.ceil(q * len(values)) - 1)]


def length_summary(lengths):
    return {'min': min(lengths), 'median': percentile(lengths, .5),
            'p95': percentile(lengths, .95), 'max': max(lengths)}


def calibrate(rows, tokenizer, calibration, metadata_limit=40):
    """Fit one policy using rows in BOTH training sets; no validation/test text."""
    if not rows:
        raise ValueError('Official and artist-disjoint training sets have no shared rows.')
    separator = encode_content(tokenizer, '.')
    fields, lengths = [], {}
    for name, label in FIELDS:
        if any(name not in row for row in rows):
            raise ValueError(f'Missing metadata column: {name}')
        sizes = [len(encode_content(tokenizer, clean_value(row[name])[0])) for row in rows]
        lengths[name] = length_summary(sizes)
        fields.append({'name': name, 'label': label,
                       'label_ids': encode_content(tokenizer, label + ':'),
                       'value_budget': max(1, percentile(sizes, .95))})
    overhead = sum(len(f['label_ids']) + len(separator) for f in fields)
    if not overhead + len(fields) <= metadata_limit < CONTEXT - 2:
        raise ValueError('Metadata limit cannot fit labels and one value token per field.')
    while overhead + sum(f['value_budget'] for f in fields) > metadata_limit:
        largest = max(fields, key=lambda f: f['value_budget'])
        largest['value_budget'] -= 1
    metadata_budget = overhead + sum(f['value_budget'] for f in fields)
    comments = [len(encode_content(tokenizer, str(row['DESCRIPTION']))) for row in rows]
    return {'schema_version': 1, 'context_length': CONTEXT,
            'tokenizer_sha256': tokenizer_identity(tokenizer),
            'comment_budget': CONTEXT - 2 - metadata_budget,
            'metadata_budget': metadata_budget, 'metadata_limit': metadata_limit,
            'fields': fields, 'separator_ids': separator,
            'missing_value': 'missing',
            'assembly': 'BOS + shared comment prefix + optional labeled metadata segments + EOS + zero padding',
            'allocation': 'training intersection field-value p95; repeatedly shrink largest budget until metadata limit fits',
            'calibration': {**calibration, 'pairs': len(rows),
                            'ids_sha256': digest(sorted(row['IMAGE_FILE'] for row in rows)),
                            'comment_lengths': length_summary(comments), 'metadata_value_lengths': lengths}}


def validate_policy(policy, tokenizer):
    if policy['schema_version'] != 1 or policy['context_length'] != CONTEXT:
        raise ValueError('Unsupported H1 text policy.')
    if policy['tokenizer_sha256'] != tokenizer_identity(tokenizer):
        raise ValueError('CLIP tokenizer differs from the calibrated policy.')
    if [(f['name'], f['label']) for f in policy['fields']] != list(FIELDS):
        raise ValueError('H1 metadata fields or order changed.')
    if policy['missing_value'] != 'missing' or policy['separator_ids'] != encode_content(tokenizer, '.'):
        raise ValueError('H1 missing-value or separator policy changed.')
    metadata_budget = 0
    for f in policy['fields']:
        if not isinstance(f['value_budget'], int) or f['value_budget'] < 1:
            raise ValueError('Invalid metadata value budget.')
        if f['label_ids'] != encode_content(tokenizer, f['label'] + ':'):
            raise ValueError('Metadata label tokens changed.')
        metadata_budget += len(f['label_ids']) + f['value_budget'] + len(policy['separator_ids'])
    if metadata_budget != policy['metadata_budget'] or policy['comment_budget'] + metadata_budget != CONTEXT - 2 or policy['comment_budget'] < 1:
        raise ValueError('Invalid CLIP token allocation.')


def build_input(row, tokenizer, policy, mode):
    """Assemble token IDs directly: never decode/re-tokenize a truncated prefix."""
    if mode not in MODES:
        raise ValueError(f'Unknown H1 text mode: {mode}')
    description = row.get('DESCRIPTION')
    if not isinstance(description, str) or not description.strip():
        raise ValueError('Missing or empty description.')
    full_comment = encode_content(tokenizer, description)
    comment = full_comment[:policy['comment_budget']]
    metadata, details = [], {}
    for f in policy['fields']:
        if f['name'] not in row:
            raise ValueError(f'Missing metadata column: {f["name"]}')
        value, missing = clean_value(row[f['name']])
        raw_ids = encode_content(tokenizer, value)
        value_ids = raw_ids[:f['value_budget']]
        metadata.extend(f['label_ids'] + value_ids + policy['separator_ids'])
        details[f['name']] = {'missing': missing, 'tokens_original': len(raw_ids),
                              'tokens_used': len(value_ids), 'truncated': len(raw_ids) > len(value_ids)}
    content = comment + (metadata if mode == 'comment_metadata' else [])
    ids = [tokenizer.encoder['<|startoftext|>']] + content + [tokenizer.encoder['<|endoftext|>']]
    if len(ids) > CONTEXT:
        raise ValueError('H1 input exceeds CLIP context; recalibrate the policy.')
    ids += [0] * (CONTEXT - len(ids))
    info = {'comment_tokens_original': len(full_comment), 'comment_tokens_used': len(comment),
            'comment_truncated': len(full_comment) > len(comment),
            'legacy_comment_would_truncate': len(full_comment) > CONTEXT - 2,
            'metadata_tokens': len(metadata) if mode == 'comment_metadata' else 0,
            'content_tokens': len(content), 'fields': details}
    return ids, info


def tokenize_rows(rows, tokenizer, policy, mode):
    validate_policy(policy, tokenizer)
    if not rows:
        raise ValueError('Cannot tokenize an empty partition.')
    inputs, details = [], []
    for row in rows:
        ids, info = build_input(row, tokenizer, policy, mode)
        inputs.append(ids)
        details.append(info)
    n = len(rows)
    stats = {'pairs': n, 'text_mode': mode, 'comment_budget': policy['comment_budget'],
             'comment_lengths': length_summary([d['comment_tokens_original'] for d in details]),
             'comment_truncated_rows': sum(d['comment_truncated'] for d in details),
             'legacy_comment_truncated_rows': sum(d['legacy_comment_would_truncate'] for d in details),
             'input_ids_sha256': digest(inputs),
             'comment_prefixes_sha256': digest([ids[1:1+d['comment_tokens_used']] for ids, d in zip(inputs, details)]),
             'metadata_fields': {f['name']: {
                 'missing_rows': sum(d['fields'][f['name']]['missing'] for d in details),
                 'truncated_rows': sum(d['fields'][f['name']]['truncated'] for d in details),
                 'missing_fraction': sum(d['fields'][f['name']]['missing'] for d in details) / n,
                 'truncated_fraction': sum(d['fields'][f['name']]['truncated'] for d in details) / n,
                 'original_value_lengths': length_summary([d['fields'][f['name']]['tokens_original'] for d in details]),
                 'value_budget': f['value_budget'],
                 'included_rows': n if mode == 'comment_metadata' else 0,
             } for f in policy['fields']}}
    stats['comment_truncated_fraction'] = stats['comment_truncated_rows'] / n
    stats['legacy_comment_truncated_fraction'] = stats['legacy_comment_truncated_rows'] / n
    return inputs, stats


def verify_calibration(policy, root, split_dir):
    """Bind every run to the same training-only calibration sources."""
    c = policy['calibration']
    if sha256(Path(root) / 'semart_train.csv') != c['official_train_sha256']:
        raise ValueError('Official training metadata differs from policy calibration.')
    if sha256(Path(split_dir) / 'manifest.json') != c['artist_disjoint_manifest_sha256']:
        raise ValueError('Saved artist-disjoint partition differs from policy calibration.')


def calibration_rows(official_train, disjoint_train):
    """Select only the training intersection, verifying shared source content."""
    official = {r['IMAGE_FILE']: r for r in official_train}
    disjoint = {r['IMAGE_FILE']: r for r in disjoint_train}
    if len(official) != len(official_train) or len(disjoint) != len(disjoint_train):
        raise ValueError('Duplicate calibration training IDs.')
    result = []
    for image_id in sorted(official.keys() & disjoint.keys()):
        a, b = official[image_id], disjoint[image_id]
        for field in ['DESCRIPTION'] + [f[0] for f in FIELDS]:
            if field not in a or field not in b or a[field] != b[field]:
                raise ValueError(f'Calibration source content differs: {image_id}/{field}')
        result.append(a)
    if not result:
        raise ValueError('Official and artist-disjoint training sets have no shared rows.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--semart-root', type=Path, required=True)
    parser.add_argument('--split-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--metadata-limit', type=int, default=40)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f'Refusing to overwrite frozen policy: {args.output}')
    official, _, _ = load_training_metadata(args.semart_root)
    disjoint, _, _ = load_training_metadata(args.semart_root, 'artist_disjoint', args.split_dir)
    rows = calibration_rows(official, disjoint)
    calibration = {'population': 'intersection of official train and saved artist-disjoint train only',
                   'official_train_sha256': sha256(args.semart_root / 'semart_train.csv'),
                   'artist_disjoint_manifest_sha256': sha256(args.split_dir / 'manifest.json')}
    tokenizer = clip_tokenizer()
    policy = calibrate(rows, tokenizer, calibration, args.metadata_limit)
    validate_policy(policy, tokenizer)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(policy, indent=2) + '\n')
    print(f'Saved frozen policy: {args.output}')
    print(f'Calibration pairs (training intersection): {len(rows)}')
    print(f'Comment budget: {policy["comment_budget"]}; metadata budget: {policy["metadata_budget"]}; special tokens: 2')
    for f in policy['fields']:
        print(f'{f["name"]}: {f["value_budget"]} value tokens')
    print('Reuse this exact policy for all four H1 runs; do not tune it using validation scores.')


if __name__ == '__main__':
    main()
