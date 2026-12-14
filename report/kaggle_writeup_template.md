# Pixels to Prognosis — Segmenting glioma with a 3D residual DynUNet

*Learning nested tumour regions from four MRI modalities within a nine-hour T4 training budget*

> Draft for Round 2 · Glioma Segmentation. Replace every bracketed field from the final run, check the settings below and remove this note. Keep the report under 2,000 words. Attach the cover and training curves.

## Why predict nested regions?

Whole tumour (WT) includes edema, tumour core (TC) excludes edema, and enhancing tumour (ET) lies inside the core. We predict three overlapping regions with sigmoid outputs so each region has a direct training signal. ET carries 25 of the 85 segmentation points and breaks ties. A separate ET channel lets us examine missed enhancement and false positives independently.

## Data and preprocessing

We use the supplied competition data exclusively. We reserve fold 0 of five stratified folds for validation. The split balances ET presence and WT volume quartile with seed 42. The final split contains [training count] training and [validation count] validation cases.

We stack T1, T1c, T2 and FLAIR in the native grid. Header checks test that inputs share the same geometry. The scans are already co-registered, so we skip resampling. We crop around nonzero voxels with a four-voxel margin and standardize each channel over nonzero intensities. The crop removes empty space and the normalization reduces differences in intensity scales.

We sample two 96³ patches per case with a 2 to 1 preference for tumour centres. Background sampling gives the model examples of normal tissue. Random flips, rotation, scaling, noise, smoothing, intensity shifts and contrast changes vary the appearance of training patches.

## Architecture and training

The residual 3D DynUNet uses five scales with 32, 64, 128, 256 and 320 feature channels. Three-dimensional convolutions use information from neighbouring slices. Skip connections carry fine spatial detail through the decoder. All weights start from random initialization.

We combine batch Dice and binary cross-entropy with deep supervision at relative weights 1, 0.5 and 0.25. Dice emphasizes overlap in small regions and cross-entropy supervises individual voxels. We use AdamW with peak learning rate 0.0003, weight decay 0.0001, ten scheduled warmup epochs, a cosine schedule over the planned 180 epochs and gradient clipping at norm 1. Mixed precision and gradient accumulation over two one-case batches give four patches per full update.

The time guard targets 8.5 T4 hours. We completed [count] epochs and selected epoch [number] using the validation segmentation score, breaking ties by ET region score. Each region combines 70% Dice with 30% normalized HD95. The score also rewards lesion detection and penalizes disconnected false-positive volume.

## Inference

We average probabilities across the original volume and three single-axis flips. Sliding windows use Gaussian weighting and 50% overlap. We threshold each region at 0.5, remove WT components smaller than 150 voxels and suppress ET when the total is below 50 voxels. We constrain core and enhancement to WT and include retained enhancement in TC. These filters can discard small true lesions. Each mask goes back into the original grid with the input affine.

## Validation and error analysis

| Region | Dice | Finite mean HD95 in mm | One-sided empty cases | Mean region score |
|---|---|---|---|---|
| WT | [value] | [value] | [count] | [value] |
| TC | [value] | [value] | [count] | [value] |
| ET | [value] | [value] | [count] | [value] |

Mean lesion sensitivity was [value] and mean false-positive volume was [value] cm³. The local validation estimate was [value] out of 85. We used the same validation split to select the checkpoint, which may make this estimate optimistic.

[Review the weakest cases privately. Quantify a recurring failure such as missed small ET or spurious disconnected WT. Explain what you observed, what remains uncertain and how adjusting the filter might affect another metric. Include no patient identifiers or competition images.]

## Compute

We used [exact GPU name]. Input inspection and split creation took [minutes]. In-loop preprocessing and validation are included in training session times. [List each session's UTC start, end, duration and completed epochs, including interrupted sessions.] Total final-model training used [hours] T4 GPU-hours. Predicting all 115 test cases took [minutes]. The seed was 42.
