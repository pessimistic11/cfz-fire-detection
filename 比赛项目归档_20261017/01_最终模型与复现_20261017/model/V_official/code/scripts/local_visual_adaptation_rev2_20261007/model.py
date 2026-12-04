"""Gradient RGB route is preserved; only no-grad selection uses frozen prefix."""
import hashlib
import torch
from scripts.local_visual_adaptation_20261006.model import Classifier, autocast, set_seed


class HybridClassifier(Classifier):
    def __init__(self, weights, arm, initial=None):
        super().__init__(weights, arm)
        if initial:
            state = torch.load(initial, map_location='cpu', weights_only=True)
            state = state.get('model_state', state)
            current = self.state_dict()
            # A warm initialization adapts the visual encoder, never shares a fitted head.
            vision = {key: value for key, value in state.items() if key.startswith('vision.')}
            expected = {key for key in current if key.startswith('vision.')}
            if set(vision) != expected:
                raise ValueError('Warm-init must contain the complete visual encoder')
            current.update(vision)
            self.load_state_dict(current, strict=True)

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
        digest = hashlib.sha256()
        state = self.vision.vision_model.state_dict()
        for key in sorted(state):
            if key.startswith('embeddings.') or any(key.startswith(f'encoder.layers.{i}.') for i in range(10)):
                value = state[key].detach().cpu().contiguous()
                digest.update(key.encode())
                digest.update(str(tuple(value.shape)).encode())
                digest.update(str(value.dtype).encode())
                digest.update(value.numpy().tobytes())
        return digest.hexdigest()


def validate_gradients(model, arm):
    trainable = {name for name, param in model.named_parameters() if param.requires_grad}
    expected = {name for name, _ in model.named_parameters() if name.startswith('head.')}
    if arm == 'adapted':
        expected |= {name for name, _ in model.named_parameters() if '.encoder.layers.10.' in name or '.encoder.layers.11.' in name}
    if trainable != expected:
        raise ValueError('Unexpected trainable parameters')
    for name, param in model.named_parameters():
        if not param.requires_grad and param.grad is not None:
            raise ValueError('Frozen parameter received a gradient: ' + name)
        if param.grad is not None and not torch.isfinite(param.grad).all():
            raise ValueError('Nonfinite gradient')
    return sorted(trainable)
