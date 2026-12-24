#!/usr/bin/env python
"""Run stage_two/train.py unchanged, but with atomic checkpoint writes.

train.py saves latest_checkpoint.pth in place; on a full or preempted scrubbed disk that destroys the
only checkpoint (it did, 2026-12-21). Here torch.save writes <path>.tmp and swaps it in when complete,
retrying a full disk. A periodic save may be skipped; a final model may not. Nothing about what is
trained changes. Same command line as train.py; run it under torchrun.
"""
import os, runpy, sys, time
import torch

_save = torch.save


def safe_save(obj, path, *a, **k):
    tmp = f'{path}.tmp'
    for t in range(6):
        try:
            _save(obj, tmp, *a, **k)
            os.replace(tmp, path)
            return
        except (RuntimeError, OSError) as e:
            print(f'WARNING: save of {path} failed (try {t + 1}/6): {str(e)[:160]}', flush=True)
            if os.path.exists(tmp):
                os.remove(tmp)
            time.sleep(float(os.environ.get('SAFE_SAVE_WAIT', 45)))
    if os.path.basename(str(path)) != 'latest_checkpoint.pth':
        raise RuntimeError(f'could not save {path}')
    print(f'WARNING: skipped {path}; the previous checkpoint is intact', flush=True)


if __name__ == '__main__':
    torch.save = safe_save
    train = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'stage_two', 'train.py')
    # This repo's rampnet, not the old checkout the shared environment's editable install points at
    sys.path[:0] = [os.path.dirname(os.path.abspath(train)), os.path.abspath(os.path.join(os.path.dirname(train), '..'))]
    import rampnet.model
    print('rampnet from', rampnet.model.__file__, flush=True)
    sys.argv[0] = train
    runpy.run_path(train, run_name='__main__')
