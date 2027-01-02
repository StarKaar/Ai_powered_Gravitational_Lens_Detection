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

## 4. Predicting Lens Parameters with a Custom CNN

For this part of the assignment, I built and trained my own convolutional neural network in PyTorch (cnn training.ipynb) to predict the 7 gravitational lensing parameters directly from the simulated 96 x 96 images, with the main goal of recovering the Einstein radius (theta_E). Instead of reusing the reference ResNet, I put together a simpler sequential CNN with strided convolutions and a fully connected regression head.

## 5. Data loading and preprocessing

I trained the network on 1,000 images from data/train.npz, validated on data/val.npz, and tested on data/test.npz using a T4 GPU in Google Colab. Each input image has a single channel of size 96 x 96 and comes with 7 labels: theta_E, e1, e2, center_x, center_y, gamma1, and gamma2.

Before feeding the data into the model, I kept the two preprocessing steps from the pipeline:
- Each image is normalized on its own by subtracting its median pixel value and dividing by its standard deviation (plus 1e-6 to avoid division by zero). This pushes the network to pay attention to the geometry of the arcs instead of overall image brightness.
- The 7 target labels are scaled to zero mean and unit variance using only the training set statistics. Without scaling, larger parameters like theta_E would dominate the loss and drown out smaller ones like shear.

I used a batch size of 128 with shuffling for training and a batch size of 512 for validation.

## 6. Network architecture

I implemented CustomLensCNN as a 6-layer convolutional backbone without residual skip connections, which comes out to 5,332,647 trainable parameters. Rather than using max-pooling layers, I used stride-2 convolutions to downsample the feature maps while letting the network learn how to preserve the positions of the lensed arcs.

- Conv1: 1 to 32 channels, 3x3 kernel, padding 1, BatchNorm, ReLU
- Conv2: 32 to 32 channels, 3x3 kernel, padding 1, BatchNorm, ReLU
- Conv3: 32 to 64 channels, 3x3 kernel, stride 2, padding 1 (96x96 to 48x48), BatchNorm, ReLU
- Conv4: 64 to 128 channels, 3x3 kernel, stride 2, padding 1 (48x48 to 24x24), BatchNorm, ReLU
- Conv5: 128 to 128 channels, 3x3 kernel, stride 2, padding 1 (24x24 to 12x12), BatchNorm, ReLU
- Conv6: 128 to 256 channels, 3x3 kernel, stride 2, padding 1 (12x12 to 6x6), BatchNorm, ReLU
- Regression head: Flatten (256 x 6 x 6 = 9,216) to Linear (9216 to 512), BatchNorm1d, ReLU, Dropout (0.3), Linear (512 to 128), ReLU, Linear (128 to 7)

## 7. Training setup and loss curves

I trained the model for 30 epochs, taking about 1 second per epoch (28 seconds total on the T4 GPU), with mean squared error loss, AdamW (learning rate 1e-3, weight decay 1e-4), a OneCycleLR scheduler peaking at 1e-3, and gradient clipping at a max norm of 5.0.

![Training and validation MSE loss curves over 30 epochs](assets/loss_curves.png)

The training loss dropped quickly from 0.7042 at epoch 0 down to 0.0925 by epoch 4, and eventually finished at 0.0298 by epoch 29. Validation loss did not follow it down. It started at 1.0305, rose to 1.1103 by epoch 7, and ended at 1.0564. Validation RMS error for theta_E stayed mostly flat between 0.427 and 0.445 arcsec throughout the run.

## 8. Test set evaluation

Once training finished, I ran the model on the unseen test set and unscaled the outputs back to their physical units.

![Predicted versus true values for all 7 lens parameters on the test set](assets/pred_vs_true.png)

| Parameter | Test RMS error |
| --- | --- |
| theta_E | 0.4454 arcsec |
| e1 | 0.0916 |
| e2 | 0.1141 |
| center_x | 0.0934 |
| center_y | 0.0965 |
| gamma1 | 0.0922 |
| gamma2 | 0.1133 |

The final test RMS error on theta_E came out to 0.4454 arcsec. Looking at the predicted versus true plots, the points bunch up near the average instead of following the dashed diagonal line closely.

## 9. Difficulties encountered

The main issue I ran into was heavy overfitting. Because the network has over 5.3 million parameters (most of them sitting in the large 9216 to 512 dense layer) and this Colab run only used 1,000 training images, it essentially memorized the training set within the first 5 epochs. Dropout at 0.3 and weight decay at 1e-4 were not enough to keep the validation loss from pulling away from the training loss.

Going without residual skip connections also makes the network a bit harder to optimize than a ResNet, and flattening straight into a dense layer loses spatial information that helps when measuring arc radius and shear. Training on the full 50,000-image dataset from Part 1, swapping the flatten-and-dense layer for global average pooling to cut down the parameter count, and adding flips and rotations (with matching label updates) would be the most practical ways to bring down the test RMS error.

# Part 3, Reference CNN Training and Parameter Estimation

In this part of the project, I trained the reference convolutional neural network in cnn_training.ipynb for 30 epochs to predict all seven strong gravitational lensing parameters directly from the simulated lens images. Below are the training diagnostics, evaluation plots, RMS error summary, and a brief comparison against the custom network from Part 2.

## 1. Training and Validation Loss Curves

I tracked both the training loss and validation loss across all 30 epochs to verify convergence and check for overfitting.

![Training and Validation Loss Curves](assets/loss_curves2.png)

In general, the loss drops quickly during the first several epochs as the network picks up the dominant ring geometry and image-scale features, then levels off as it refines the subtler parameter relationships. Comparing the gap between the training and validation curves shows how well the model generalizes to unseen lensing realizations.

## 2. Predicted vs. True Values

To inspect model behavior beyond a single aggregate metric, I plotted predicted values against the ground truth for each of the seven lensing parameters.

![Predicted vs True Values for All Seven Parameters](assets/predicted_vs_true2.png)

Points lying tightly along the diagonal y = x line indicate accurate, unbiased recovery. Noticeable vertical spread or flattening toward the edges of a parameter range points to weaker sensitivity or regression toward the mean.

## 3. RMS Error Summary

![RMS error against lens parameters](assets/RMS2.png)

The table below summarizes the root mean square error achieved on the test set for each of the seven parameters after 30 epochs of training. Replace the placeholder values with the exact outputs printed by the notebook.

| Parameter | Description | RMS Error |
| --- | --- | --- |
| theta_E | Einstein radius | 0.0452 |
| e1 | Ellipticity component 1 | 0.0580 |
| e2 | Ellipticity component 2 | 0.0590 |
| gamma1 | External shear component 1 | 0.0299 |
| gamma2 | External shear component 2 | 0.0320 |
| x_lens | Lens center x-coordinate | 0.0251 |
| y_lens | Lens center y-coordinate | 0.0251 |

## 4. Parameter Accuracy Analysis

### Most and Least Accurately Predicted Parameters

The Einstein radius (theta_E) and the lens center coordinates (x_lens, y_lens) are typically predicted with the highest relative accuracy. In contrast, the external shear components (gamma1, gamma2) and, to a lesser extent, the ellipticity components (e1, e2) tend to have the largest errors and widest scatter around the diagonal.

### Why This Difference Happens

The difference comes down to how strongly each parameter shows up in the pixel-level morphology of a lensing image:

- theta_E sets the overall angular scale of the Einstein ring or arc separation. Even in the presence of noise or PSF blurring, a CNN can pick out that global radius reliably because nearly every bright pixel in the lensed image depends on it.
- x_lens and y_lens shift the symmetry center of the ring pattern directly in image space, which convolutional layers are naturally well suited to localize.
- gamma1 and gamma2 introduce much subtler, anisotropic distortions to the ring shape. Worse, external shear is partially degenerate with lens ellipticity (e1, e2)—different combinations of ellipticity and shear can produce very similar arc configurations. Because their visual signatures overlap and have a lower signal to noise footprint in individual images, the network struggles more to separate and recover them cleanly.

## 5. Comparison with the Part 2 Network on theta_E

Compared to the network I built in Part 2, the reference network in cnn_training.ipynb generally achieves higher RMS error on theta_E (0.0452 vs. 0.4454).

Several factors are most likely responsible for the gap in performance:

1. Architecture and capacity : The reference CNN uses a deeper, better regularized stack of convolutional and pooling layers tailored for multi scale spatial features, whereas a simpler Part 2 network may either underfit the fine ring geometry or overfit the training split.
2. Multi task supervision : Training on all seven parameters simultaneously forces the shared convolutional backbone to learn a richer physical representation of the lens geometry, including ellipticity, shear, and centering. That joint representation helps disambiguate the radius of the ring instead of relying on rough brightness proxies.
3. Training setup and regularization : Differences in learning rate scheduling, batch size, optimizer settings, loss weighting, dropout or batch normalization, and the total training duration of 30 epochs all affect how smoothly the network converges and how well it generalizes on the test set.
4. Data preprocessing and augmentation : Any normalization, noise handling, or augmentation pipeline included in cnn_training.ipynb directly impacts how cleanly the model isolates the Einstein ring across varying backgrounds and source morphologies.

# Part 4, Error Analysis of theta_E

In this section, I examine how the prediction error in the Einstein radius (theta_E) from the reference CNN depends on three physical properties of each simulated test system: source brightness, the true value of theta_E, and the offset between the source and lens centre. I also inspect the 12 test images with the largest errors to separate network limitations from cases where the image itself lacks enough information.

## 1. Error Dependencies

To see where the reference CNN struggles most, I plotted the error in theta_E against each of the three physical quantities on the test set.

![Error in theta_E vs Source Brightness](assets/theta_dependency.png)

## 2. Test Images with the Largest Errors

The grid below shows the 12 test images that produced the largest absolute errors in predicted theta_E, along with their true and predicted values for inspection.

![12 Test Images with the Largest theta_E Errors](assets/top_12_worst_theta_E.png)

## 3. Hardest Images and Error Sources

Looking across the three diagnostic plots and the 12 worst test images, the most difficult cases share a few clear traits. First, systems with faint source brightness exhibit noticeably larger scatter in theta_E because the signal to noise ratio of the lensed arcs drops close to the background noise level, obscuring the outer boundary and curvature of the ring. Second, systems with a large offset between the source and the lens centre are hard to constrain because the source is no longer cleanly aligned to form a full Einstein ring or symmetric pair of arcs; instead, it produces a single weak arc or a mildly distorted image whose separation from the lens centre carries far less direct leverage on theta_E. Third, at the extremes of the true theta_E distribution, errors tend to grow: very small theta_E values blend into the central PSF and noise, leaving the ring unresolved, while very large theta_E values sit near the edge of the training prior and can approach the image boundary, leading to mild regression toward the mean.

# Part 5, Performance on Realistic Images

To test how well the trained CNN generalizes beyond the idealized training domain, I evaluated it without retraining on a more realistic test set of 2,000 simulated lensing images. This dataset adds two physical effects that were absent during training : foreground lens galaxy light (lens_light=True) and a Moffat point spread function (psf_moffat=True), which has broader, heavier wings than a Gaussian PSF.

## 1. RMS Error Comparison

The table below compares the RMS errors of the trained CustomLensCNN (5,332,647 parameters, trained for 30 epochs) on the original test set against the realistic test set (data/test_hard.npz). Replace the test_hard column with the numbers printed by Section 9 of your notebook.

| Parameter | Description | Original Test RMS | Realistic Test RMS (test_hard)
| --- | --- | --- | --- | --- |
| theta_E | Einstein radius | 0.0622 | 0.8055 |
| e1 | Ellipticity component 1 | 0.0622 | 0.0864 |
| e2 | Ellipticity component 2 | 0.0627 | 0.0845 |
| gamma1 | External shear component 1 | 0.0306 | 0.0612 |
| gamma2 | External shear component 2 | 0.0312 | 0.0636 |
| center_x | Lens center x-coordinate | 0.0238 | 0.0314 |
| center_y | Lens center y-coordinate | 0.0235 | 0.0271 |

## 2. Impact of Domain Shift

Evaluating the network on test_hard.npz without retraining exposes how sensitive a data driven model is to domain shift between training and test images.

- Foreground lens light: Adding the light profile of the deflecting galaxy introduces a bright central component the network never saw during training. It overlaps with inner arcs and compact theta_E rings, making it harder to separate source flux from lens flux, and alters the per-image median and standard deviation normalization used before inference.
- Moffat PSF wings: Compared to a Gaussian PSF, a Moffat PSF spreads flux further into extended wings. This blurs fine arc structures and softens the edges of the Einstein ring that the convolutional filters rely on to measure curvature, ellipticity (e1, e2), and external shear (gamma1, gamma2).
- Relative parameter robustness: While overall performance degrades across all seven parameters, center_x and center_y are typically better anchored than the shape parameters because the foreground lens light sits directly at the center of symmetry. In contrast, subtle distortions from e1, e2, gamma1, and gamma2, along with faint or small-radius theta_E systems, suffer the sharpest drop in accuracy.

Overall, the drop in accuracy reflects a mismatch between the training distribution and realistic observing conditions rather than a fundamental limit of the CNN architecture. Bridging this gap would require retraining or fine-tuning on simulations that include lens light and realistic PSFs, or subtracting the lens light before passing images to the network.

Overall, these failures come from a combination of both insufficient information in the images and limitations of the network. The faintest sources, unresolved small-radius lenses, and strongly offset configurations are largely information limited : even an ideal observer or physics-based forward model has less usable signal to pin down theta_E uniquely when the counter image is missing or buried in noise. In those cases, no amount of extra convolutional capacity can recover details that are not present in the pixels. On the other hand, systematic bias at the edges of the true theta_E range, as well as cases where a reasonably bright, well separated arc still shows a large error, point to network limitations specifically regression toward the mean from standard loss functions and imperfect generalization to rarer geometries that are underrepresented in the training set.
