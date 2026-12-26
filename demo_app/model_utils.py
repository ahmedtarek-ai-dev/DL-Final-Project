# Shared inference utilities for the Flower demo (app.py / predict.py).
# Checkpoints are the notebook "small_state" files: trainable weights + buffers only,
# so pretrained backbones are rebuilt from torchvision ImageNet weights and then
# the checkpoint is loaded with strict=False (exactly like the notebook load_run).
import pathlib
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms as T

CLASSES = ['pink primrose', 'hard-leaved pocket orchid', 'canterbury bells', 'sweet pea', 'wild geranium', 'tiger lily', 'moon orchid', 'bird of paradise', 'monkshood', 'globe thistle', 'snapdragon', "colt's foot", 'king protea', 'spear thistle', 'yellow iris', 'globe-flower', 'purple coneflower', 'peruvian lily', 'balloon flower', 'giant white arum lily', 'fire lily', 'pincushion flower', 'fritillary', 'red ginger', 'grape hyacinth', 'corn poppy', 'prince of wales feathers', 'stemless gentian', 'artichoke', 'sweet william', 'carnation', 'garden phlox', 'love in the mist', 'cosmos', 'alpine sea holly', 'ruby-lipped cattleya', 'cape flower', 'great masterwort', 'siam tulip', 'lenten rose', 'barberton daisy', 'daffodil', 'sword lily', 'poinsettia', 'bolero deep blue', 'wallflower', 'marigold', 'buttercup', 'daisy', 'common dandelion', 'petunia', 'wild pansy', 'primula', 'sunflower', 'lilac hibiscus', 'bishop of llandaff', 'gaura', 'geranium', 'orange dahlia', 'pink-yellow dahlia', 'cautleya spicata', 'japanese anemone', 'black-eyed susan', 'silverbush', 'californian poppy', 'osteospermum', 'spring crocus', 'iris', 'windflower', 'tree poppy', 'gazania', 'azalea', 'water lily', 'rose', 'thorn apple', 'morning glory', 'passion flower', 'lotus', 'toad lily', 'anthurium', 'frangipani', 'clematis', 'hibiscus', 'columbine', 'desert-rose', 'tree mallow', 'magnolia', 'cyclamen', 'watercress', 'canna lily', 'hippeastrum', 'bee balm', 'pink quill', 'foxglove', 'bougainvillea', 'camellia', 'mallow', 'mexican petunia', 'bromelia', 'blanket flower', 'trumpet creeper', 'blackberry lily', 'common tulip', 'wild rose']
NUM_CLASSES = len(CLASSES)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODELS_DIR = pathlib.Path(__file__).resolve().parent / "models"

# Chosen full-run checkpoints (best run per family by validation accuracy)
CHECKPOINTS = {
    "custom": "custom_noaug_best.pt",
    "vgg": "vgg_ft_lr1e4_best.pt",
    "resnet": "resnet_ft_lr1e4_best.pt",
    "googlenet": "googlenet_ft_lr1e4_best.pt",
}
ENSEMBLE_ORDER = ["custom", "vgg", "resnet", "googlenet"]

EVAL_TF = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                     T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


class CustomCNN(nn.Module):
    def __init__(self, width=32, dropout=0.3):
        super().__init__()
        layers, c_in = [], 3
        for c_out in [width, width * 2, width * 4, width * 8]:
            layers += [nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(), nn.MaxPool2d(2)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, NUM_CLASSES))

    def forward(self, x):
        return self.head(self.features(x))


def build_model(name):
    if name == "custom":
        return CustomCNN(dropout=0.3)
    if name == "vgg":
        m = models.vgg16(weights="IMAGENET1K_V1")
        m.classifier[2].p = m.classifier[5].p = 0.3
        m.classifier[6] = nn.Linear(4096, NUM_CLASSES)
        return m
    if name == "resnet":
        m = models.resnet50(weights="IMAGENET1K_V2")
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(2048, NUM_CLASSES))
        return m
    if name == "googlenet":
        m = models.googlenet(weights="IMAGENET1K_V1")
        m.aux_logits = False
        m.dropout.p = 0.3
        m.fc = nn.Linear(1024, NUM_CLASSES)
        return m
    raise ValueError(f"unknown model {name!r}")


def checkpoint_status():
    return {k: (MODELS_DIR / v).exists() for k, v in CHECKPOINTS.items()}


def load_predictor(mode):
    # mode: "ensemble" or one of CHECKPOINTS keys. Returns dict name->eval model on DEVICE.
    names = ENSEMBLE_ORDER if mode == "ensemble" else [mode]
    missing = [CHECKPOINTS[n] for n in names if not (MODELS_DIR / CHECKPOINTS[n]).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing checkpoint file(s) in demo_app/models/: " + ", ".join(missing) +
            " - download them from the run output folder out/ (see demo_app/models/README.md).")
    loaded = {}
    for n in names:
        model = build_model(n)
        state = torch.load(MODELS_DIR / CHECKPOINTS[n], map_location="cpu")
        model.load_state_dict(state, strict=False)
        loaded[n] = model.to(DEVICE).eval()
    return loaded


@torch.no_grad()
def predict_topk(models, image, topk=5):
    x = EVAL_TF(image.convert("RGB")).unsqueeze(0).to(DEVICE)
    probs = None
    for model in models.values():
        p = model(x).float().softmax(1).cpu()
        probs = p if probs is None else probs + p
    probs = (probs / len(models))[0]
    values, indices = torch.topk(probs, k=topk)
    return [(CLASSES[int(i)], float(v)) for v, i in zip(values, indices)]
