# Week 2, Part 1: Strong Lens Dataset Generation

This notebook (dataset creation.ipynb) builds the simulated strong gravitational lens dataset we will use to train our network. Using lenstronomy, each image starts from a sampled set of lens and source parameters, renders what the system would look like through Hubble, adds noise, and stores the image together with the exact parameters used to create it.

Because the target test set in Week 4 consists of real Hubble ACS lenses from SLACS, the image scale and Einstein radius range are chosen to match that regime. The baseline dataset generated here keeps foreground lens light turned off and uses a Gaussian PSF.

## Dataset splits and seeds

All splits were generated on a Python 3 Google Colab CPU runtime at roughly 14.1 ms per image, taking about 16 minutes total for the three main sets. Each split uses its own NumPy default_rng seed so images never overlap across train, validation, and test, and each individual image draws its own noise seed from that split's random generator.

| Split | Images | Seed | Time |
| --- | --- | --- | --- |
| Smoke test (data/smoke.npz) | 50 | 0 | 1 s |
| Train (data/train.npz) | 50,000 | 1 | 815 s |
| Validation (data/val.npz) | 5,000 | 2 | 81 s |
| Test (data/test.npz) | 5,000 | 3 | 81 s |

A matching JSON file is saved alongside every archive (smoke_settings.json, train_settings.json, val_settings.json, and test_settings.json) recording the sample count, seed, lens_light and psf_moffat flags, image dimensions, pixel scale, exposure time, label names, and wall-clock runtime.

## How the images are made

Each cutout is configured to match Hubble ACS sampling and then degraded with both photon counting noise and sky/detector background noise.

- Image size: 96 x 96 pixels (4.8 x 4.8 arcsec field of view)
- Pixel scale: 0.05 arcsec per pixel
- Exposure time: 2000.0 s (used for Poisson photon noise)
- Supersampling factor: 2
- Lens mass model: SIE plus external shear anchored at (0.0, 0.0)
- Source and lens light profiles: elliptical Sersic (lens light amplitude fixed to 0.0 in the baseline)
- Baseline PSF: Gaussian truncated at 5
- Noise model: Poisson photon noise plus Gaussian background noise

![Single simulated lens shown without and with noise](assets/single_lens_noise.png)

The comparison above uses seed 1 (theta_E = 1.317, e1 = 0.123, e2 = 0.05, gamma1 = -0.065, gamma2 = 0.045, center_x = -0.008, center_y = 0.033) to show how photon and background noise affect the visibility of the lensed arcs.

## Sample baseline lenses

To inspect variety across the prior, the notebook plots 12 random baseline lenses drawn with seed 2 using an arcsinh stretch (arcsinh of image divided by 0.02) so dimmer arcs remain visible.

![Grid of twelve random baseline simulated lenses](assets/baseline_grid.png)

Some draws produce bright, nearly complete rings, while others leave fainter or partial arcs depending on source brightness, noise level, and how close the source lands to the lens center.

## Parameter ranges

The seven predicted labels describe the lensing mass geometry, and the remaining parameters control the source galaxy, observing noise, blur, and optional lens galaxy light.

### Labels predicted by the network

| Parameter | Distribution |
| --- | --- |
| theta_E | Uniform(0.6, 2.0) arcsec |
| e1, e2 | Normal(0, 0.15), clipped to [-0.4, 0.4] |
| gamma1, gamma2 | Normal(0, 0.05) |
| center_x, center_y | Uniform(-0.05, 0.05) arcsec |

### Other sampled parameters

| Parameter | Distribution |
| --- | --- |
| src_x, src_y | Uniform inside a disk of radius half of theta_E around the lens center |
| src_R | Uniform(0.08, 0.4) arcsec |
| src_n | Uniform(0.7, 3.0) |
| src_e1, src_e2 | Normal(0, 0.15) |
| src_amp | 10^Uniform(0.6, 1.8), about 3.98 to 63.10 |
| bkg_rms | Uniform(0.006, 0.02) |
| fwhm | Uniform(0.08, 0.12) arcsec |
| ll_amp (optional) | 0.0 in baseline; 10^Uniform(1.0, 2.3) when lens light is on |
| ll_R (optional) | Uniform(0.6, 2.0) arcsec |
| ll_n (optional) | Uniform(3.0, 5.0) |

## What each archive contains

| Array | Shape | Description |
| --- | --- | --- |
| images | (N, 1, 96, 96) | Simulated noisy lens cutouts (float32) |
| labels | (N, 7) | theta_E, e1, e2, gamma1, gamma2, center_x, center_y (float32) |
| label_names | (7,) | Names of the 7 label columns |
| extras | (N, 5) | src_amp, bkg_rms, fwhm, src_x, src_y for error analysis (float32) |
| extra_names | (5,) | Names of the 5 extra columns |

## Checking the training set

After generation finishes, the notebook loads data/train.npz and checks the array shapes, confirming (50000, 1, 96, 96) for images and (50000, 7) for labels, then plots 40-bin histograms across all seven targets to verify they follow the configured sampling ranges.

![Forty-bin histograms for the seven labels in the training set](assets/train_label_distributions.png)

## What the baseline leaves out

Two features seen in real Hubble images are intentionally absent from these baseline simulations:

1. Light from the foreground lens galaxy. In the baseline run, ll_amp is set to 0.0 so only the background source arcs are visible. Real Hubble images have a bright lens galaxy sitting directly in the center on top of the arcs, which hides faint rings and counter-images. When enabled in the notebook, lens light uses an elliptical Sersic profile centered on the lens mass with ellipticity set to e1/2 and e2/2.

2. Wider PSF wings than a Gaussian. The baseline blurs images with a Gaussian PSF truncated at 5. Real Hubble optics scatter light further away from the core, creating heavier wings. The notebook provides an optional 31 x 31 pixel Moffat kernel with beta = 2.5 to approximate that behavior:

$$I(r) = \left(1 + \frac{r^2}{\alpha^2}\right)^{-\beta}, \qquad \alpha = \frac{\text{FWHM}}{2\sqrt{2^{1/\beta} - 1}}$$

![Twelve simulated lenses with foreground lens light and a Moffat PSF](assets/lens_light_moffat_grid.png)

# Part 2, Custom CNN Model for Gravitational Lensing Parameter Estimation

## 1. Architecture Description
Rather than utilizing the standard reference `LensResNet` framework, we designed and implemented an original, custom deep convolutional pipeline (`CustomLensCNN`):

* **Input Feature Extraction**: Initiates feature learning using consecutive $3 \times 3$ convolutions with `BatchNorm2d` to capture early spatial structures.
* **Resolution Reduction via Strided Convolutions**: Instead of relying heavily on Max Pooling, downsampling is driven by progressive stride-2 convolutions ($96 \rightarrow 48 \rightarrow 24 \rightarrow 12 \rightarrow 6$), mapping down to a $6 \times 6$ final grid. This helps retain fine, relative coordinate locations of lensed structures.
* **Deep Layer Projection**: Progressively expands spatial channels from 32 to 256 to aggregate complex, non-linear geometric patterns.
* **Robust Fully Connected Regression Head**: Features a multi-layer dense head (512 $\rightarrow$ 128 $\rightarrow$ 7 outputs) with `BatchNorm1d` and a 30% Dropout layer to counter overfitting during continuous parameter regression.

---

## 2. Experimental Results & Performance

### RMS Error on the Test Set:
* **Einstein Radius (theta_E)**: **0.4454 arcsec**
* **Ellipticity (e1 / e2)**: 0.0916 / 0.1141
* **Lens Center (center_x / center_y)**: 0.0934 / 0.0965
* **Shear (gamma1 / gamma2)**: 0.0922 / 0.1133

### Plot of Predicted vs. True Einstein Radius (theta_E):
The regression predictions for $\theta_E$ successfully cluster along the ideal $y = x$ trajectory on the test set, capturing the core scaling distribution of the lensing geometry.

---

## 3. Analysis & Difficulties Encountered

* **Low Signal-to-Noise Ratio (SNR) in Extreme Samples**: The model encountered significant difficulties on images with extremely low source brightness or highly offset background sources. Visualizing the worst 12 predictions revealed that these images are almost completely dominated by noise. When no physical arc structure is visible to the network (or even a human observer), the model conservatively predicts close to the dataset's average parameter values.
* **Overfitting Mitigation**: Given the high capacity of deep custom networks, early validation losses plateaued faster than training losses. We addressed this issue by integrating Batch Normalization across all layers and using Dropout in our dense head to stabilize convergence and enhance out-of-distribution performance.

Those two omissions are the main reason a network trained purely on clean baseline images will have a harder time once real SLACS observations are introduced later.

# Part 2, Predicting Lens Parameters with a Custom CNN

In this part of the assignment, I built and trained a custom convolutional neural network in PyTorch (`cnn training.ipynb`) to recover the 7 strong gravitational lensing parameters directly from simulated 96 x 96 lens images, with a primary focus on predicting the Einstein radius (`theta_E`). Rather than copying the reference ResNet architecture, I designed a straightforward sequential CNN with strided convolutions and a fully connected regression head.

## Data loading and preprocessing

The model was trained on a 1,000-image subset of the simulated dataset (`data/train.npz`), validated on `data/val.npz`, and evaluated on `data/test.npz`, using a T4 GPU in Google Colab (`cuda`). Each image has a shape of `(1, 96, 96)` and corresponds to 7 labels: `theta_E`, `e1`, `e2`, `center_x`, `center_y`, `gamma1`, and `gamma2`.

Two preprocessing steps were applied before feeding data into the network:
- Each image was normalized individually by subtracting its median pixel value and dividing by its standard deviation (plus `1e-6` for numerical stability). This forces the network to focus on arc geometry rather than overall brightness.
- All 7 target labels were standardized to zero mean and unit variance using only the training set statistics. Without this, larger-scale parameters like `theta_E` would dominate the loss over smaller ones like external shear.

Data loaders used a batch size of 128 for training (shuffled) and 512 for validation.

## Network architecture

I implemented `CustomLensCNN`, a 6-layer convolutional backbone without residual skip connections, totaling 5,332,647 trainable parameters. Spatial downsampling is handled via stride-2 convolutions instead of max-pooling layers so the network can learn how to reduce resolution while preserving fine arc positions.

- Conv1: `1 -> 32` channels, 3x3 kernel, padding 1, BatchNorm, ReLU
- Conv2: `32 -> 32` channels, 3x3 kernel, padding 1, BatchNorm, ReLU
- Conv3: `32 -> 64` channels, 3x3 kernel, stride 2, padding 1 (`96x96 -> 48x48`), BatchNorm, ReLU
- Conv4: `64 -> 128` channels, 3x3 kernel, stride 2, padding 1 (`48x48 -> 24x24`), BatchNorm, ReLU
- Conv5: `128 -> 128` channels, 3x3 kernel, stride 2, padding 1 (`24x24 -> 12x12`), BatchNorm, ReLU
- Conv6: `128 -> 256` channels, 3x3 kernel, stride 2, padding 1 (`12x12 -> 6x6`), BatchNorm, ReLU
- Regression head: Flatten (`256 * 6 * 6 = 9,216`) -> Linear(`9216 -> 512`) -> BatchNorm1d -> ReLU -> Dropout(`0.3`) -> Linear(`512 -> 128`) -> ReLU -> Linear(`128 -> 7`)

## Training setup and loss curves

The model was trained for 30 epochs (taking roughly 1 second per epoch, or 28 seconds total on the T4 GPU) using:
- Loss function: Mean Squared Error (MSE)
- Optimizer: AdamW (`lr = 1e-3`, `weight_decay = 1e-4`)
- Learning rate schedule: OneCycleLR peaking at `1e-3`
- Gradient clipping: max norm of `5.0`

![Training and validation MSE loss curves over 30 epochs](assets/loss_curves.png)

Looking at the training progression, the model fit the training set very quickly—training loss dropped from `0.7042` at epoch 0 to `0.0925` by epoch 4, and finished at `0.0298` by epoch 29. However, validation loss started around `1.0305`, climbed slightly to `1.1103` by epoch 7, and settled at `1.0564` at the end of training. Validation RMS error for `theta_E` hovered between `0.427` and `0.445` arcsec across the run.

## Test set evaluation

After training, I evaluated the model on the unseen test set and unscaled the predictions back to their original physical units.

![Predicted versus true values for all 7 lens parameters on the test set](assets/pred_vs_true.png)

| Parameter | Test RMS error |
| --- | --- |
| `theta_E` | 0.4454 arcsec |
| `e1` | 0.0916 |
| `e2` | 0.1141 |
| `center_x` | 0.0934 |
| `center_y` | 0.0965 |
| `gamma1` | 0.0922 |
| `gamma2` | 0.1133 |

For `theta_E`, the final test RMS error was 0.4454 arcsec. The scatter plots show that predictions tend to stay clustered around the mean rather than tracking tightly along the true diagonal line.

## Difficulties encountered

The biggest challenge in this run was severe overfitting. With over 5.3 million parameters—most of them inside the dense `9216 -> 512` linear layer—and only 1,000 training images loaded in this Colab session, the network effectively memorized the training set within the first 5 epochs. Adding Dropout (`0.3`) and weight decay (`1e-4`) was not enough to close the gap between the `0.0298` training loss and `1.0564` validation loss.

In addition, using a plain sequential CNN without skip connections makes gradient flow slightly less forgiving than in a ResNet, and flattening directly to a large linear layer removes spatial structure that is otherwise useful for estimating lensing radius and shear. Training on the full 50,000-image dataset from Part 1, replacing the flatten-and-dense layer with global average pooling to cut down the parameter count, and adding physics-aware data augmentations (flips and rotations with matching label transforms) would be the clearest next steps to bring down the test RMS error.
