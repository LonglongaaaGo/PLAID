# PLAID: Patch Gaussian Latent Discriminant Modeling for Few-Shot Biometric Image Verification

[![arXiv](https://img.shields.io/badge/arXiv-2612.08487-b31b1b.svg)](https://arxiv.org/abs/2612.08487)
[![GitHub Stars](https://img.shields.io/github/stars/LonglongaaaGo/PLAID?style=social)](https://github.com/LonglongaaaGo/PLAID/stargazers)
[![Visitors](https://visitor-badge.laobi.icu/badge?page_id=LonglongaaaGo.PLAID)](https://github.com/LonglongaaaGo/PLAID)
[![License](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](LICENSE)

Official PyTorch implementation of **PLAID**.

PLAID verifies whether a signature or fingerprint image is genuine or forged, given only a few genuine and a few forgery images of the same identity. It needs no training. A frozen pre-trained network (CNN, Transformer, or Mamba) extracts patch features. At every patch position, PLAID fits one Gaussian for the genuine class and one for the forgery class, and then learns a discriminant hyperplane between them. When a new identity is added, only its own few-shot images are needed, and no network is retrained.

<img src="imgs/framework.png" width="800"/>

## News

- **2026-12-08**: The paper is available on [arXiv](https://arxiv.org/abs/2612.08487).
- **2026-12-04**: Code released.

##### What we have released
- [x] Modeling and testing codes
- [x] Split files of all 8 datasets used in the paper
- [x] Scripts to reproduce the main results

## Requirements

```bash
git clone https://github.com/LonglongaaaGo/PLAID.git
cd PLAID
pip install -r requirements.txt
```

Pre-trained weights are downloaded automatically, from torchvision for the CNNs and from Hugging Face for the ViTs.

## Dataset

We cannot redistribute the images, so please obtain each dataset from its original provider:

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

Each dataset is arranged with one folder per identity:

```
data/<dataset>/<identity>/train/good/    genuine support pool
data/<dataset>/<identity>/train/forge/   forgery support pool
data/<dataset>/<identity>/test/good/     genuine test images
data/<dataset>/<identity>/test/forge/    forgery test images
```

- The last 20% of identities (in natural sort order) are the test identities. The other 80% are only used to train the learning-based baselines; PLAID never uses them.
- Within each identity, the images are split equally into the support pool (`train`) and the test set (`test`).
- The split files in `splits/` list every image used in the paper. Build the layout with:

```bash
python tools/build_dataset.py --split splits/GPDS-150.txt --raw_root /path/to/GPDS --out_root data/GPDS-150
```

- For CEDAR, please first set the image backgrounds to white. In the original release, genuine and forged signatures have different background intensities, so the two classes could be separated by the background alone:

```bash
python tools/cedar_white_background.py --in_root /path/to/CEDAR/signatures --out_root /path/to/CEDAR_white
python tools/build_dataset.py --split splits/CEDAR.txt --raw_root /path/to/CEDAR_white --out_root data/CEDAR
```

- Note: in the original BHSig260 release, the genuine images of Hindi identity 123 are named `H-S-124-G-*`, so `build_dataset.py` cannot match the genuine images of Hindi identities 123 and 124 and reports a warning. Both are training identities and are not used by PLAID.

## Modeling

PLAID does not train a network. For each test identity, `train.py` draws k genuine and k forgery images from the support pool, fits the patch Gaussians, and saves the per-patch hyperplanes:

```bash
python train.py --data_root data/CEDAR --backbone resnet18 --shot 8 --seed 111 --out_dir runs/CEDAR_resnet18/seed111
```

`--backbone` can be:
- `resnet18`, `resnet34`, `resnet50`, `resnet101`, `resnet152`
- `densenet121`, `densenet161`
- `convnext_tiny`, `convnext_small`, `convnext_base`
- `vit_base`, `vit_large`, `vit_huge`

## Testing

`test.py` scores the test images of each identity and reports AUROC, F1-max and ACC-max. Pass several run directories (one per seed) to get mean ± std:

```bash
python test.py --runs runs/CEDAR_resnet18/seed*
```

- AUROC is threshold-free.
- F1-max and ACC-max use, for each identity, the threshold that maximizes the F1-score on its test set, so they are upper bounds of threshold-dependent performance.

## Reproducing the paper

The paper reports the mean ± std over seeds 111, 222, 333, 444 and 555, with 8-shot support sets and mean aggregation:

```bash
bash scripts/reproduce.sh data runs
```

## Results

AUROC (%) with 8-shot support images (mean over 5 seeds). Fingerprint identities have only 5 genuine and 6–8 forgery support images.

| Backbone | CEDAR | GPDS-150 | Bengali | Hindi | GPDS-Synthetic | Digital Persona | Green Bit | Biometrika |
|---|---|---|---|---|---|---|---|---|
| ResNet-18 | 98.83 | 97.88 | 98.77 | 99.57 | 93.55 | 90.22 | 99.74 | 92.13 |
| ResNet-152 | 99.42 | **98.42** | 99.18 | **99.71** | **94.55** | 93.19 | 99.86 | 95.56 |
| ViT-base | **99.74** | 94.58 | **99.96** | 99.70 | 88.24 | **99.30** | **100.00** | **99.68** |

Please see the paper for the comparison with other methods and the results of all 16 backbones.

## License

This code is released under [CC BY-NC 4.0](LICENSE) for non-commercial use only. Each dataset keeps its own license and terms of use.

## Bibtex

- If you find our code useful, please cite our paper:

  ```bibtex
  @article{lu2026plaid,
    title   = {PLAID: Patch Gaussian Latent Discriminant Modeling for Few-Shot Biometric Image Verification},
    author  = {Lu, Wanglong and Wang, Jikai and Zheng, Jingjing and Gong, Minglun and Rezaeipourfarsangi, Sima and de Melo, Vin{\'i}cius Veloso and Shoeleh, Farzaneh and Tricco, Terrence and Zhao, Hanli and Jiang, Xianta},
    journal = {arXiv preprint arXiv:2612.08487},
    year    = {2026}
  }
  ```

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=LonglongaaaGo/PLAID&type=Date)](https://star-history.com/#LonglongaaaGo/PLAID&Date)
