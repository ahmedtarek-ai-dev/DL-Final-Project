# Model checkpoints for the demo

Place the four chosen full-run checkpoint files here (download them from the run output folder
`MyDrive/DL_results/project1/out/` on Google Drive, or regenerate them by running the notebook):

- `custom_noaug_best.pt` (CustomCNN, validation 0.521)
- `vgg_ft_lr1e4_best.pt` (VGG16 fine-tuned, validation 0.784)
- `resnet_ft_lr1e4_best.pt` (ResNet50 fine-tuned, validation 0.864 - best single model)
- `googlenet_ft_lr1e4_best.pt` (GoogLeNet fine-tuned, validation 0.811)

These are the notebook's compact (*small_state*) checkpoints: trainable weights + buffers only.
The demo rebuilds each ImageNet backbone with torchvision and loads the checkpoint with `strict=False`,
exactly like the notebook's `load_run`. This folder is git-ignored for `*.pt` files.
