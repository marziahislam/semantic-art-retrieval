"""Parameter selection and complete trainable-weight checkpoints for H2/H3."""
import re

MODES = ('both', 'image_only')


def block_indices(names, prefix):
    pattern = re.compile(re.escape(prefix) + r'(\d+)\.')
    indices = sorted({int(m.group(1)) for name in names if (m := pattern.match(name))})
    if not indices or indices != list(range(len(indices))):
        raise ValueError(f'Expected contiguous transformer block indices under {prefix}')
    return indices


def select_trainable_names(names, mode, blocks):
    """Select final residual blocks plus the corresponding projection(s)."""
    names = set(names)
    if mode not in MODES or type(blocks) is not int or blocks not in (2, 4):
        raise ValueError('Use mode both/image_only and exactly 2 or 4 final blocks.')
    if not {'visual.proj', 'text_projection', 'logit_scale'} <= names:
        raise ValueError('Expected OpenAI CLIP ViT projection and logit-scale names.')
    visual = block_indices(names, 'visual.transformer.resblocks.')
    text = block_indices(names, 'transformer.resblocks.')
    if blocks > min(len(visual), len(text)):
        raise ValueError('Requested more blocks than the encoders contain.')
    selected = {'visual.proj'}
    prefixes = [f'visual.transformer.resblocks.{i}.' for i in visual[-blocks:]]
    if mode == 'both':
        selected.add('text_projection')
        prefixes += [f'transformer.resblocks.{i}.' for i in text[-blocks:]]
    selected.update(name for name in names if any(name.startswith(prefix) for prefix in prefixes))
    return selected


def configure_model(model, mode, blocks):
    parameters = dict(model.named_parameters())
    selected = select_trainable_names(parameters, mode, blocks)
    for name, parameter in parameters.items():
        parameter.requires_grad_(name in selected)
    spec = {'mode': mode, 'blocks': blocks,
            'visual_block_indices': block_indices(parameters, 'visual.transformer.resblocks.')[-blocks:],
            'text_block_indices': (block_indices(parameters, 'transformer.resblocks.')[-blocks:] if mode == 'both' else []),
            'trainable_names': sorted(selected),
            'trainable_parameters': sum(parameters[name].numel() for name in selected),
            'trainable_shapes': {name: list(parameters[name].shape) for name in sorted(selected)},
            'logit_scale_frozen': True, 'outside_block_layer_norms_frozen': True,
            'embeddings_and_visual_stem_frozen': True}
    return parameters, selected, spec


def group_name(name):
    for prefix in ('visual.transformer.resblocks.', 'transformer.resblocks.'):
        if name.startswith(prefix):
            return prefix + name[len(prefix):].split('.')[0]
    return name


def snapshot_trainable(parameters, names):
    return {name: parameters[name].detach().cpu().clone() for name in sorted(names)}


def restore_trainable(parameters, names, weights):
    """Fail before mutating anything if an adapter has missing/extra/bad tensors."""
    import torch
    if set(weights) != set(names):
        raise ValueError('Checkpoint trainable parameter names differ from the configured adaptation.')
    for name in names:
        weight, parameter = weights[name], parameters[name]
        if weight.shape != parameter.shape or weight.dtype != parameter.dtype or not torch.isfinite(weight).all():
            raise ValueError(f'Invalid checkpoint weight: {name}')
    with torch.no_grad():
        for name in names:
            parameter = parameters[name]
            parameter.copy_(weights[name].to(device=parameter.device))


def audit_gradients(parameters, names):
    """Require signal per selected block/projection, allowing zero-gradient entries."""
    import torch
    maxima = {}
    for name, parameter in parameters.items():
        if name not in names:
            if parameter.grad is not None:
                raise RuntimeError(f'Frozen parameter has a gradient: {name}')
            continue
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise RuntimeError(f'Missing/non-finite gradient: {name}')
        group = group_name(name)
        maxima[group] = max(maxima.get(group, 0.), float(parameter.grad.abs().max()))
    if not maxima or any(value <= 0 for value in maxima.values()):
        raise RuntimeError('A selected block/projection received no nonzero gradient.')
    return maxima


def audit_first_update(parameters, names, before):
    import torch
    deltas, group_maxima = {}, {}
    for name, parameter in parameters.items():
        after = parameter.detach().cpu()
        if name not in names:
            if not torch.equal(after, before[name]):
                raise RuntimeError(f'Frozen parameter changed: {name}')
        else:
            if not torch.isfinite(after).all():
                raise RuntimeError(f'Non-finite updated parameter: {name}')
            delta = float((after-before[name]).abs().max())
            deltas[name] = delta
            group = group_name(name)
            group_maxima[group] = max(group_maxima.get(group, 0.), delta)
    if not group_maxima or any(value <= 0 for value in group_maxima.values()):
        raise RuntimeError('A selected block/projection did not update.')
    return {'trainable_max_abs_changes': deltas, 'group_max_abs_changes': group_maxima,
            'all_frozen_parameters_unchanged': True,
            'audit_scope': 'first optimizer step only'}
