"""Run one paired image through the trained FIQG/FGSRQA model."""

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from Fidelity_gatedSRQ import Fidelity_gated


ROOT = Path(__file__).resolve().parent
MEAN = [0.19626807, 0.1795438, 0.15205812]
STD = [0.095049776, 0.08909995, 0.08472371]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'Fidelity_gated_02gatelatest' / 'best.pth')
    parser.add_argument('--sr', type=Path, default=ROOT / 'ISRGen-QA' / 'SR' / 'ATD_x2_0820x2.png')
    parser.add_argument('--hr', type=Path, default=ROOT / 'ISRGen-QA' / 'HR' / '0820.png')
    parser.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    args = parser.parse_args()

    device = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else args.device
    if device == 'auto':
        device = 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested, but torch.cuda.is_available() is false')

    transform = transforms.Compose([
        transforms.Resize((768, 768)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    model = Fidelity_gated(width=1024, depth=2, hidden=128, pretrained=False)
    try:
        weights = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    except TypeError:
        weights = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(weights, strict=True)
    model = model.to(device).eval()

    with Image.open(args.sr) as image:
        sr = transform(image.convert('RGB')).unsqueeze(0).to(device)
    with Image.open(args.hr) as image:
        hr = transform(image.convert('RGB')).unsqueeze(0).to(device)
    with torch.inference_mode():
        score = model(sr, hr).item()
    print(f'device={device} sr={args.sr.name} hr={args.hr.name} predicted_MOS={score:.6f}')


if __name__ == '__main__':
    main()
