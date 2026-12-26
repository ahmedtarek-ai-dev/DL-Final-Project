# Command-line inference demo (same models as the Streamlit app).
# Usage:  python demo_app/predict.py <image> [--model ensemble|resnet|vgg|googlenet|custom] [--topk 5]
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from PIL import Image

from model_utils import load_predictor, predict_topk


def main():
    ap = argparse.ArgumentParser(description="Predict the flower species in one image.")
    ap.add_argument("image")
    ap.add_argument("--model", default="ensemble", choices=["ensemble", "resnet", "vgg", "googlenet", "custom"])
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()
    try:
        models = load_predictor(args.model)
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        return 2
    top = predict_topk(models, Image.open(args.image), topk=args.topk)
    for label, prob in top:
        print(f"{label}: {prob:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
