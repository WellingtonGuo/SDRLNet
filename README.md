# SDRLNet

**Spatial–Spectral Decoupled Reinforcement Learning for Single Multispectral Image Super-Resolution**

SDRLNet reconstructs a four-band multispectral image at 4× the input resolution. It uses the red, green, blue, and near-infrared bands to estimate a single panchromatic image. The spatial branch super-resolves this image to recover fine detail. The spectral branch then fuses that detail with the original multispectral observations.

At each reverse diffusion step, the model measures how well the reconstruction preserves spatial structure and spectral information. These residuals guide the next step. During fine-tuning, Group Relative Policy Optimization (GRPO) ranks multiple reconstructions of the same input using four rewards for image quality, spatial consistency, spectral consistency, and spatial–spectral decomposition.

## Weights

Pretrained model weights will be released soon on Baidu Netdisk.

## Installation

Use Python 3.10 or later and a PyTorch build compatible with your hardware. Run all commands from the repository root.

```bash
python -m pip install -e ".[iqa,logging]"
```

For inference or training with local rewards, install the core dependencies only.

```bash
python -m pip install -r requirements.txt
```

## Training

Run the three stages in order. Each stage loads the checkpoint from the preceding stage using the paths in its YAML configuration.

| Stage | Objective | Iterations | Initial learning rate |
| --- | --- | ---: | ---: |
| M2P | Learn to predict a panchromatic image from four spectral bands | 20,000 | 1e-4 |
| Reference | Train the diffusion model with an L1 reconstruction loss | 100,000 | 2e-4 |
| GRPO | Optimize the diffusion policy against a frozen reference | 30,000 | 1e-5 |

```bash
python train.py -opt options/train/m2p.yml
python train.py -opt options/train/reference.yml
python train.py -opt options/train/grpo.yml
```

The default GRPO configuration uses MANIQA, a fitted four-band NR-HSIQA model, and a pretrained SatMAE encoder. It samples four candidates per input over 20 reverse diffusion steps.

## Inference

```bash
python test.py -opt options/test/test.yml
```

By default, predictions are saved as four-band NumPy arrays in `results/SDRLNet_test/`.

## Local reward variant

To train without external reward models, replace the GRPO stage with the local variant. It uses image gradients, spectral angles, and local patch features. Use the matching inference configuration to load its checkpoint.

```bash
python train.py -opt options/train/grpo_local.yml
python test.py -opt options/test/local.yml
```
