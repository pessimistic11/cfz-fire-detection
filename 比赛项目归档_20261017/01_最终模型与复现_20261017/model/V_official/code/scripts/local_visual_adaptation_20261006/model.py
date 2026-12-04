"""Same normalized visual classifier; adaptation changes gradient scope only."""
import torch
from transformers import SiglipVisionModel

class Classifier(torch.nn.Module):
    def __init__(self,weights,arm):
        super().__init__()
        if arm not in ('frozen','adapted'):raise ValueError('arm')
        self.vision=SiglipVisionModel.from_pretrained(weights,local_files_only=True,attn_implementation='eager',dtype=torch.float32)
        self.head=torch.nn.Linear(self.vision.config.hidden_size,1)
        for p in self.vision.parameters():p.requires_grad_(False)
        if arm=='adapted':
            for block in self.vision.vision_model.encoder.layers[-2:]:
                for p in block.parameters():p.requires_grad_(True)
        self.eval()
    def forward(self,x):
        features=self.vision(pixel_values=x).pooler_output
        return self.head(torch.nn.functional.normalize(features.float(),dim=-1)).squeeze(-1)
    def groups(self):
        groups=[{'params':self.head.parameters(),'lr':1e-3}]
        extra=[p for p in self.vision.parameters() if p.requires_grad]
        if extra:groups.append({'params':extra,'lr':1e-5})
        return groups

def set_seed(seed=20261006):
    import random,numpy as np
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False

def autocast():return torch.autocast('cuda',dtype=torch.bfloat16)

def max_views(model,tensors,microbatch=8):
    """First maximum; all inputs immutable. Used for exact max-gradient routing."""
    with torch.no_grad(),autocast():
        values=torch.cat([model(tensors[k:k+microbatch].cuda()) for k in range(0,len(tensors),microbatch)]).float()
    if not torch.isfinite(values).all():raise ValueError('Nonfinite logits')
    index=int(values.argmax())
    return index,values.cpu()
