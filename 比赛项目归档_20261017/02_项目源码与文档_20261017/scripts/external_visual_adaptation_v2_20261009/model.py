"""D3 model: the external-initialized visual classifier with a byte-frozen reference head.

Construction order is fixed: build from the base weights and the frozen seed, load the
external initialization's encoder (the temporary head and optimizer state are discarded),
then load the byte-identical pre-training reference head. Everything outside the last two
encoder blocks and the head stays frozen and value-identical to the base model; the
ten-layer prefix identity must not move during external training.
"""
import hashlib
import importlib.metadata
import platform

from .common import CONTRACT, InputError, NumericFailure, TrainingFailure, sha, sha_bytes

ARM = 'adapted'          # the only trainable arm in this branch: last two blocks + head


def _torch():
    import torch
    return torch


def build_model(weights, *, external_encoder=None, reference_head=None):
    """Build the external-initialized classifier (lazy import so schemas stay CPU-importable)."""
    import torch
    from scripts.local_visual_adaptation_20261006.model import Classifier
    from .inputs import apply_reference_head

    class _ExternalClassifier(Classifier):
        def __init__(self):
            super().__init__(str(weights), ARM)
            if external_encoder is not None:
                load_external_encoder(self, external_encoder)
            if reference_head is not None:
                apply_reference_head(self, reference_head)

        def prefix(self, pixels):
            vision = self.vision.vision_model
            hidden = vision.embeddings(pixels)
            for layer in vision.encoder.layers[:-2]:
                hidden = layer(hidden, None)
            return hidden

        def normalized_tail(self, hidden):
            vision = self.vision.vision_model
            for layer in vision.encoder.layers[-2:]:
                hidden = layer(hidden, None)
            pooled = vision.head(vision.post_layernorm(hidden))
            return torch.nn.functional.normalize(pooled.float(), dim=-1)

        def normalized_rgb(self, pixels):
            return torch.nn.functional.normalize(self.vision(pixel_values=pixels).pooler_output.float(), dim=-1)

        def feature_logits(self, features):
            return self.head(features).squeeze(-1)

        def prefix_logits(self, hidden):
            return self.feature_logits(self.normalized_tail(hidden))

        def prefix_identity(self):
            return _prefix_identity_from_state(self.vision.vision_model.state_dict())

    return _ExternalClassifier()


def encoder_tensor_shas(state):
    """Per-tensor byte SHA over the complete visual encoder, stable and name-sorted."""
    return {name: sha_bytes(value.detach().cpu().numpy())
            for name, value in sorted(state.items()) if name.startswith('vision.')}


def frozen_tensor_shas(model):
    """All frozen visual tensors, including pooling/post-layernorm outside the prefix."""
    trainable = {name for name, value in model.named_parameters() if value.requires_grad}
    return {name: sha_bytes(value.detach().cpu().numpy()) for name, value in model.state_dict().items()
            if name.startswith('vision.') and name not in trainable}


def load_external_encoder(model, path):
    """Load only the encoder from the external initialization; head/optimizer are discarded."""
    torch = _torch()
    payload = torch.load(str(path), map_location='cpu', weights_only=True)
    state = payload.get('model_state', payload)
    vision = {name: value for name, value in state.items() if name.startswith('vision.')}
    current = model.state_dict()
    expected = {name for name in current if name.startswith('vision.')}
    if set(vision) != expected:
        raise InputError('External initialization must contain the complete visual encoder')
    for name, value in vision.items():
        if list(value.shape) != list(current[name].shape):
            raise InputError('External initialization shape: ' + name)
    current.update(vision)
    model.load_state_dict(current, strict=True)
    return encoder_tensor_shas(vision)


def verify_external_initialization(init_path, weights, *, seed=CONTRACT['seed']):
    """E acceptance: outside the last two blocks every visual tensor equals the base model.

    Also returns the ten-layer prefix identity of the initialization, which must equal the
    base model's prefix identity (the external run may not move the prefix).
    """
    torch = _torch()
    from scripts.local_visual_adaptation_20261006.model import Classifier, set_seed
    payload = torch.load(str(init_path), map_location='cpu', weights_only=True)
    state = payload.get('model_state', payload)
    vision = {name: value for name, value in state.items() if name.startswith('vision.')}
    set_seed(seed)
    base = Classifier(str(weights), ARM)
    base_state = base.state_dict()
    changed, missing = [], []
    for name, value in sorted(base_state.items()):
        if not name.startswith('vision.'):
            continue
        if name not in vision:
            missing.append(name)
            continue
        last_two = any(f'encoder.layers.{block}.' in name for block in (10, 11))
        if last_two:
            continue
        if sha_bytes(value.numpy()) != sha_bytes(vision[name].numpy()):
            changed.append(name)
    if missing or changed:
        raise NumericFailure('External initialization changed frozen tensors: missing=%s changed=%s'
                             % (missing[:5], changed[:5]))
    base_prefix = _prefix_identity_from_state(base_state)
    init_prefix = _prefix_identity_from_state(vision)
    if base_prefix != init_prefix:
        raise NumericFailure('External initialization moved the ten-layer prefix identity')
    trainable_moved = sum(
        1 for name, value in vision.items()
        if any(f'encoder.layers.{block}.' in name for block in (10, 11))
        and sha_bytes(value.numpy()) != sha_bytes(base_state[name].numpy()))
    if trainable_moved == 0:
        raise TrainingFailure('External initialization shows no movement in the last two blocks')
    frozen_checked = sum(1 for name in base_state if name.startswith('vision.')
                         and not any(f'encoder.layers.{block}.' in name for block in (10, 11)))
    del base
    return {'prefix_parameter_sha256': base_prefix, 'frozen_tensors_checked': frozen_checked,
            'last_two_blocks_moved_tensors': trainable_moved,
            'encoder_tensor_shas': encoder_tensor_shas(vision)}


def _prefix_identity_from_state(state):
    digest = hashlib.sha256()
    canonical = {}
    for name, value in state.items():
        key = name.removeprefix('vision.vision_model.')
        if key in canonical:
            raise InputError('Duplicate canonical prefix key: ' + key)
        canonical[key] = value
    checked = 0
    for key in sorted(canonical):
        if key.startswith('embeddings.') or any(key.startswith(f'encoder.layers.{i}.') for i in range(10)):
            value = canonical[key].detach().cpu().contiguous()
            digest.update(key.encode())
            digest.update(str(tuple(value.shape)).encode())
            digest.update(str(value.dtype).encode())
            digest.update(value.numpy().tobytes())
            checked += 1
    if checked == 0:
        raise InputError('No prefix tensors found; an empty digest is not a prefix identity')
    return digest.hexdigest()


def base_prefix_identity(weights, *, seed=CONTRACT['seed']):
    torch = _torch()
    from scripts.local_visual_adaptation_20261006.model import Classifier, set_seed
    set_seed(seed)
    model = Classifier(str(weights), ARM)
    identity = _prefix_identity_from_state(model.state_dict())
    del model
    return identity


def validate_gradients(model):
    """Trainable set is exactly head + last two blocks; frozen tensors carry no gradient."""
    torch = _torch()
    trainable = {name for name, param in model.named_parameters() if param.requires_grad}
    expected = {name for name, _ in model.named_parameters() if name.startswith('head.')}
    expected |= {name for name, _ in model.named_parameters()
                 if '.encoder.layers.10.' in name or '.encoder.layers.11.' in name}
    if trainable != expected:
        raise TrainingFailure('Unexpected trainable parameters: ' + ','.join(sorted(trainable ^ expected)[:5]))
    for name, param in model.named_parameters():
        if not param.requires_grad and param.grad is not None:
            raise TrainingFailure('Frozen parameter received a gradient: ' + name)
        if param.grad is not None and not torch.isfinite(param.grad).all():
            raise TrainingFailure('Nonfinite gradient: ' + name)
    return sorted(trainable)


def optimizer(model):
    """AdamW with the frozen two-group learning rates; every task starts from step 0."""
    torch = _torch()
    return torch.optim.AdamW(model.groups(), weight_decay=CONTRACT['weight_decay'],
                             betas=(.9, .999), eps=1e-8)


def runtime_lock(model):
    """Measured execution mode; recording it is not proof, validate_runtime_lock is."""
    torch = _torch()
    config = model.vision.config
    return {
        'python': platform.python_version(),
        'torch': torch.__version__, 'transformers': importlib.metadata.version('transformers'),
        'cuda': torch.version.cuda, 'bf16_supported': bool(torch.cuda.is_bf16_supported()),
        'matmul_tf32': bool(torch.backends.cuda.matmul.allow_tf32),
        'cudnn_tf32': bool(torch.backends.cudnn.allow_tf32),
        'attention': str(getattr(config, '_attn_implementation', None)),
        'attention_dropout': float(getattr(config, 'attention_dropout', float('nan'))),
        'eval_mode': not model.training,
        'parameters': sorted(name for name, _ in model.named_parameters()),
        'trainable': sorted(name for name, value in model.named_parameters() if value.requires_grad),
    }


def validate_runtime_lock(lock):
    """The frozen execution contract; a mismatch stops instead of degrading."""
    problems = []
    if not str(lock.get('python', '')).startswith(CONTRACT['locked_python']):
        problems.append('python')
    if lock.get('torch') != CONTRACT['locked_torch']:
        problems.append('torch')
    if lock.get('transformers') != CONTRACT['locked_transformers']:
        problems.append('transformers')
    if lock.get('cuda') != CONTRACT['locked_cuda']:
        problems.append('cuda')
    if lock.get('bf16_supported') is not True:
        problems.append('bf16')
    if lock.get('matmul_tf32') is not False or lock.get('cudnn_tf32') is not False:
        problems.append('tf32')
    if lock.get('attention') != CONTRACT['attention']:
        problems.append('attention')
    if lock.get('attention_dropout') != 0.0:
        problems.append('attention_dropout')
    if lock.get('eval_mode') is not True:
        problems.append('eval_mode')
    parameters = set(lock.get('parameters', []))
    layers = sorted({block for block in map(encoder_block, parameters) if block is not None})
    head = {name for name in parameters if name.startswith('head.')}
    if sorted(head) != ['head.bias', 'head.weight'] or len(layers) != 12:
        problems.append('model_structure')
    if layers and layers[-2:] != [10, 11]:
        problems.append('last_blocks')
    expected = head | {name for name in parameters if encoder_block(name) in (10, 11)}
    if set(lock.get('trainable', [])) != expected:
        problems.append('trainable_parameters')
    if problems:
        raise TrainingFailure('Runtime lock mismatch: ' + ','.join(sorted(set(problems))))
    return lock


def encoder_block(name):
    marker = 'encoder.layers.'
    if marker not in name:
        return None
    return int(name.split(marker)[1].split('.')[0])
