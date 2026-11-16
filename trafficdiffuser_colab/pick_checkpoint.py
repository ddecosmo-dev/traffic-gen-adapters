#!/usr/bin/env python3
"""Choose the checkpoint to resume a training from.

Every candidate file is opened in full. A checkpoint that cannot be read (for example one that was
still being written to Google Drive when Colab disconnected) is rejected, and of the readable ones
the furthest along (highest global step) is chosen. The result is printed as one JSON line that
starts with ``RESULT``:

    RESULT {"chosen": "<path or null>", "epoch": 11, "global_step": 74976, "rejected": [...]}

`epoch` is the 0-based epoch the checkpoint was saved in, so training continues with epoch + 1.

Run it with the repository's Python (it needs PyTorch):
    /content/TrafficDiffuser/.venv/bin/python pick_checkpoint.py CKPT [CKPT ...]
"""
import json
import sys

import torch


def main():
    readable, rejected = [], []
    for path in sys.argv[1:]:
        try:
            # Our own files; they hold the argparse Namespace, which weights_only=True refuses.
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            if not checkpoint.get('state_dict') or not checkpoint.get('optimizer_states'):
                raise ValueError('no model weights or optimizer state inside')
            readable.append((int(checkpoint['global_step']), int(checkpoint['epoch']), path))
        except Exception as error:   # truncated or damaged file
            rejected.append({'path': path, 'error': f'{type(error).__name__}: {error}'[:200]})
    result = {'chosen': None, 'epoch': None, 'global_step': None, 'rejected': rejected}
    if readable:
        step, epoch, path = max(readable)
        result.update(chosen=path, epoch=epoch, global_step=step)
    print('RESULT ' + json.dumps(result))


if __name__ == '__main__':
    main()
