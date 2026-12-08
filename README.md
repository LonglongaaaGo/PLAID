# PLAID: Patch Gaussian Latent Discriminant Modeling for Few-Shot Biometric Image Verification

Official implementation of PLAID ([arXiv:2612.08487](https://arxiv.org/abs/2612.08487)).

PLAID is training-free. For every enrolled identity it uses a frozen pre-trained network to extract patch embeddings from a few genuine and a few forgery support images. It then fits a Gaussian per class at every patch position and derives a regularized LDA hyperplane per position. A query image is scored by averaging the per-patch forgery probabilities.

## Installation

```bash
pip install -r requirements.txt
```

## Data

Each dataset is arranged with one folder per identity:

```
data/<dataset>/<identity>/train/good/    genuine support pool
data/<dataset>/<identity>/train/forge/   forgery support pool
data/<dataset>/<identity>/test/good/     genuine test images
data/<dataset>/<identity>/test/forge/    forgery test images
```

The last 20% of identities, in natural sort order, are the test identities. The remaining 80% are only used to train the learning-based baselines; PLAID never uses them. Within each identity, the images are split equally into the support pool (`train`) and the test set (`test`).

We cannot redistribute the images. Obtain each dataset from its original provider. Then build the layout with the split file in `splits/`, which lists every image of the subset used in the paper:

```bash
python tools/build_dataset.py --split splits/GPDS-150.txt --raw_root /path/to/GPDS --out_root data/GPDS-150
```

For CEDAR, first set the image backgrounds to white. In the original release, genuine and forged signatures have different background intensities, which would let the classes be separated by the background alone:

```bash
python tools/cedar_white_background.py --in_root /path/to/CEDAR/signatures --out_root /path/to/CEDAR_white
python tools/build_dataset.py --split splits/CEDAR.txt --raw_root /path/to/CEDAR_white --out_root data/CEDAR
```

| Dataset | Folder / split file | Train / test identities | Source |
|---|---|---|---|
| CEDAR | `CEDAR` | 44 / 11 | [CEDAR signature database](https://cedar.buffalo.edu/NIJ/data/signatures.rar), University at Buffalo |
| GPDS-150 (150 identities of GPDS) | `GPDS-150` | 120 / 30 | [GPDS databases](https://gpds.ulpgc.es/downloadnew/download.htm) (license agreement required) |
| BHSig260 Bengali | `Bengali` | 80 / 20 | BHSig260, Pal et al., DAS 2016 ([download](https://drive.google.com/open?id=0B29vNACcjvzVc1RfVkg5dUh2b1E)) |
| BHSig260 Hindi | `Hindi` | 128 / 32 | BHSig260, Pal et al., DAS 2016 (same download) |
| GPDS-Synthetic (first 1,000 identities) | `GPDS-Synthetic` | 800 / 200 | [GPDS databases](https://gpds.ulpgc.es/downloadnew/download.htm) (license agreement required) |
| LivDet 2015 Digital Persona | `DigitalPersona` | 104 / 26 | LivDet 2015 (request from the LivDet organizers) |
| LivDet 2015 Green Bit | `GreenBit` | 104 / 26 | LivDet 2015 |
| LivDet 2015 Biometrika | `Biometrika` | 104 / 26 | LivDet 2015 |

In the original BHSig260 release, the genuine images of Hindi identity 123 are named `H-S-124-G-*`, so `build_dataset.py` cannot match the genuine images of Hindi identities 123 and 124. Both are training identities and are not used by PLAID. The script reports them as a warning.

## Usage

**Modeling ("training").** For each test identity, `train.py` draws k genuine and k forgery images from the support pool, fits PLAID, and saves the per-patch hyperplanes:

```bash
python train.py --data_root data/CEDAR --backbone resnet18 --shot 8 --seed 111 --out_dir runs/CEDAR_resnet18/seed111
```

**Testing.** `test.py` scores the test images of each identity and reports AUROC, F1-max and ACC-max. Pass several run directories (one per seed) to get mean ± std:

```bash
python test.py --runs runs/CEDAR_resnet18/seed*
```

F1-max and ACC-max use, for each identity, the threshold that maximizes the F1-score on that identity's test set. They are therefore upper bounds of threshold-dependent performance. AUROC is threshold-free.

**Reproducing the paper.** The paper reports the mean ± std over seeds 111, 222, 333, 444 and 555 with 8-shot support sets and mean aggregation:

```bash
bash scripts/reproduce.sh data runs
```

## Backbones

`--backbone` accepts the following values:
- `resnet18`, `resnet34`, `resnet50`, `resnet101`, `resnet152`
- `densenet121`, `densenet161`
- `convnext_tiny`, `convnext_small`, `convnext_base`
- `vit_base`, `vit_large`, `vit_huge`

Pre-trained weights are downloaded automatically, from torchvision for the CNNs and from Hugging Face for the ViTs.

## License

This code is released under [CC BY-NC 4.0](LICENSE) for non-commercial use only. Each dataset keeps its own license and terms of use.

## Citation

```bibtex
@article{lu2026plaid,
  title   = {PLAID: Patch Gaussian Latent Discriminant Modeling for Few-Shot Biometric Image Verification},
  author  = {Lu, Wanglong and Wang, Jikai and Zheng, Jingjing and Gong, Minglun and Rezaeipourfarsangi, Sima and de Melo, Vin{\'i}cius Veloso and Shoeleh, Farzaneh and Tricco, Terrence and Zhao, Hanli and Jiang, Xianta},
  journal = {arXiv preprint arXiv:2612.08487},
  year    = {2026}
}
```
