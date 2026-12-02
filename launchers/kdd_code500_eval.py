"""Evaluate the two completed CodeAlpaca adapters on the same device."""
import json
import math
import sys
from pathlib import Path

import torch
from kdd_rr_train import build_model


@torch.inference_mode()
def evaluate(root):
    model, pad = build_model(root, 0)
    params = [p for p in model.parameters() if p.requires_grad]
    data = torch.load(root / 'data/code-0.pt', map_location='cpu', weights_only=True)
    if len(data['holdout']) != 60 or data['seed'] != 0 or data['task'] != 'code':
        raise ValueError('unexpected holdout')
    for method in ('fedmezo', 'step_round_robin'):
        folder = root / 'runs/code/seed-0' / method
        saved = torch.load(folder / 'checkpoint.pt', weights_only=True, mmap=True, map_location='cpu')
        metrics = json.loads((folder / 'metrics.json').read_text())
        if saved['round'] != 500 or saved['history'][500] != metrics['500']:
            raise ValueError(f'incomplete checkpoint for {method}')
        for p, w in zip(params, saved['weights'], strict=True):
            if p.shape != w.shape or p.dtype != w.dtype:
                raise ValueError('adapter shape or dtype changed')
            p.copy_(w)
        losses = []
        for idx in data['holdout']:
            x = data['input_ids'][idx][None].cuda()
            y = data['labels'][idx][None].cuda()
            losses.append(model(input_ids=x, labels=y, attention_mask=x.ne(pad)).loss.item())
        if not all(map(math.isfinite, losses)):
            raise FloatingPointError(method)
        print(json.dumps(dict(method=method,round=500,gpu=torch.cuda.get_device_name(),
                              heldout_loss=sum(losses)/len(losses),logged_loss=metrics['500'],
                              evaluation_forwards=len(losses))),flush=True)


if __name__ == '__main__':
    evaluate(Path(sys.argv[1]))
