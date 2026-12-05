"""Inspect downloaded PyTorch checkpoints without running inference."""
from __future__ import annotations
import argparse
from pathlib import Path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--dir',type=Path,default=Path(__file__).resolve().parent/'checkpoints')
    args=ap.parse_args()
    try:
        import torch
    except ImportError as exc:
        raise SystemExit('Install torch first: see README.md') from exc
    files=sorted(args.dir.glob('*.pt'))
    if not files:
        print(f'No .pt checkpoints found under: {args.dir}')
        print('Download 5 ConvNeXt checkpoints from Kaggle V2 Output → checkpoints/')
        return
    for path in files:
        obj=torch.load(path,map_location='cpu',weights_only=True)
        print('---',path.name, f'({path.stat().st_size / 1024**2:.1f} MiB)')
        if not isinstance(obj,dict) or 'state_dict' not in obj:
            print('Unsupported checkpoint structure');continue
        for key in ['model_name','fold','epoch','img_size','best_macro_f1']:
            print(f'{key}:',obj.get(key))
        print('classes:',', '.join(obj.get('class_names',[])))
        print('tensors:',len(obj['state_dict']))

if __name__=='__main__':
    main()
