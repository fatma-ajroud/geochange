# Methodology

Last updated: 2026-12-11. This page is updated as the project advances.

GeoChange detects newly built areas in monthly satellite images from the SpaceNet 7 dataset. This page lists the choices made in the pipeline and how well each one is supported. Results on the validation and test areas are in section 3. Each choice has one of four labels:

- **Sourced:** stated in a paper or in official documentation, which is cited.
- **Tested:** checked on the project data, with the evidence named.
- **Our definition:** a definition chosen for this project.
- **Rule of thumb:** a reasonable guess with neither a source nor a test. Where a sensitivity test was run, its result is given: a threshold is changed slightly to see whether the conclusions still hold.

## 1. Data

- **Source.** The SpaceNet 7 (MUDS) training set: 60 areas, each a series of monthly satellite images of the same place. Images are 1,024 × 1,024 pixels, with 18 to 26 months per area (median 24) [1, §3.1]. Labels are public only for these 60 areas [2, §3]. The data is licensed CC BY-SA 4.0 [1].
- **Labels.** One outline (polygon) per building, with an identifier that stays the same across months [1, §3.2]. A second set of outlines, the unusable-data mask (UDM), marks clouds and image positioning errors larger than one pixel [1, §3.2].
- **Images.** All 1,219 unpacked images use the web-map projection EPSG:3857 with a pixel size of 4.777 m (tested). On the ground, one pixel covers about 4.777 m × cos(latitude) [2, §8.2].
- **Building size.** The median building covers about 12 pixels [1, §3.2]; in the usable areas of this project it is about 10 pixels (tested).

## 2. Choices

### 2.1 Labels and months

| Choice | Label | Basis |
| --- | --- | --- |
| A building is new in the first month its identifier appears. | Our definition | Identifiers persist across months [1, §3.2]. Annotators edited labels only when confident, so a label can lag behind construction [1, §3.3]. The challenge winners made a similar assumption on their predictions: a building appears once and then persists [2, §8.1]. Neither paper formally defines a new building. Comparing the identifier lists of two months is not reliable: in a label check of ten areas, six had months with many labels missing, and in the largest pair of one area this comparison gave 9,887 new buildings against 224 by first appearance. |
| A month is invalid if more than 5 % of the buildings present before and after it are missing from it. | Rule of thumb | Motivated by a tested case: in one area, 487 of the 488 buildings missing in June 2018 lie under the cloud mask. With this rule, 111 of 1,423 months are invalid. At a cut-off of 2 % and 10 %, 1,274 and 1,339 months are valid (1,312 at 5 %), and 49 and 55 areas are usable (54 at 5 %). |
| Months are paired by calendar gap, not by position in the list. | Tested | Months are missing in 31 of the 54 usable areas, because images with too much cloud or haze were removed [1, §3.1]. Pairing by position paired the wrong months. The correction lowered the pairs at a three-month gap from 1,006 to 960. Unit tests in `tests/test_labels.py` check it. |
| Month gaps of 3 and 6 months are used. | Rule of thumb | New buildings are rare at short gaps. In a ten-area sample, the median tile held about 190, 630 and 1,400 new-building pixels at gaps of 1, 3 and 6 months. |
| An area is usable with at least 12 valid months, 8 valid pairs at a 3-month gap and a median of 100 new-building pixels per pair. | Rule of thumb | 54 of 60 areas pass. One area went from 8 to 5 pairs after the calendar correction and dropped out, so results depend on these numbers. Requiring 6 or 8 pairs keeps 54 areas; requiring 10 keeps 48. |
| Building outlines are read from `labels_match_pix`. | Tested | In the sample area these outlines use image pixel coordinates and carry the persistent identifier. The three label folders hold the same number of buildings (2,273 in January 2018). See `notebooks/1.1-fa-sample-area-anatomy.ipynb`. |

### 2.2 Areas and split

| Choice | Label | Basis |
| --- | --- | --- |
| Whole areas, not random image patches, are assigned to train, validation and test. | Sourced | The challenge trains on 60 areas and tests on others [1, §5; 2, §3]. Patches from one area look alike, so mixing them across sets would inflate scores. |
| Neighbouring areas (tile numbers within 2) stay in the same set. | Rule of thumb | A few areas are adjacent tiles of the same city. The distance of 2 is our choice. |
| The split is 38 / 8 / 8 areas (about 70 / 15 / 15 %), with random seed 495. The list of areas is frozen before training. | Rule of thumb (shares, seed); tested (freeze) | The seed only makes the split repeatable. Removing one area moved 11 of the other 54 areas to another set, hence the freeze. The split holds 694, 122 and 144 pairs at a 3-month gap (train, validation, test) and 607, 102 and 119 at a 6-month gap. With 8 test areas, test scores will vary: the median number of new-building pixels per 3-month pair ranges from 122 to 1,751 across them. |

### 2.3 Cloud masks and image size

| Choice | Label | Basis |
| --- | --- | --- |
| Pixels marked 255 in the unusable-data mask are ignored in training and scoring. | Sourced, tested | The mask covers clouds and positioning errors [1, §3.2]. All 152 masks of the usable areas contain only the values 0 and 255. A mask does not imply missing labels: 83 of the 152 masked months pass the label rule above. |
| Images 1,023 pixels wide or high are padded to 1,024, and the padding is ignored. | Our definition (tentative) | 371 of 1,219 images (16 of 54 areas) are one pixel short. Their ground extent is one pixel smaller, so nothing was stretched. |

### 2.4 Models

| Choice | Label | Basis |
| --- | --- | --- |
| **B1, image difference.** A pixel is a new building when the mean colour change over the three bands is above one cut-off. A second version first removes the typical brightness change of each band in the patch. | Sourced (method); our definition (brightness correction) | Image differencing is the classic simplest change-detection method [4]. The correction removes shifts of a whole patch caused by season, haze and sun angle. The cut-off is chosen on the validation areas. No training is needed. |
| **B3, Siamese U-Net.** One encoder with shared weights reads both dates. The features of the two dates are joined at every stage, by concatenation and by absolute difference, and a U-Net decoder gives one score per pixel. | Sourced (design); our definition (sizes) | Residual blocks in the encoder [5], decoder with skip connections [6], and the two ways of joining the dates from [7]. Four stages with 16, 32, 64 and 128 channels (1,188,641 parameters), trained from scratch. Four stages instead of five keep the smallest buildings from vanishing. The sizes were chosen small for a first baseline and not tuned. The last layer starts at a probability of 0.01 per pixel, as recommended in [3] for rare positives. |
| **Hybrid (h1).** B3 plus one Transformer layer on the deepest features, before the two dates are joined. Both dates form one sequence, so every position can look at every position of both dates. | Our definition, based on [8] | BIT [8] also places both dates in one sequence, but first shortens each date to a few positions. Here every position of the deepest stage is kept (1,024 per date, 2,048 in all for a 256 × 256 patch). Four attention heads, no dropout, a fixed sine and cosine position code and one learned code per date. These details are our choices and were not tested separately. The hybrid has 1,387,169 parameters. |

### 2.5 Training and evaluation

| Choice | Label | Basis |
| --- | --- | --- |
| Training uses random 256 × 256 pixel patches, 2,000 per epoch, in batches of 8. | Rule of thumb | Patch size is limited by memory. The other two numbers are not tuned. |
| AdamW with a learning rate of 0.001 and weight decay of 0.01, decreasing to zero along a cosine curve. Runs of 20 and of 60 epochs. The epoch with the best validation F1 is kept. | Rule of thumb; tested (epochs) | Common defaults, not tuned. Going from 20 to 60 epochs raised the validation F1 from 30.5 to 33.4 % for B3 and from 31.4 to 33.5 % for the hybrid. |
| The loss is focal loss plus Dice loss with equal weights. | Sourced (losses); our definition (weights) | The baseline in [1, §5] uses this pair. Focal loss [3] reduces the weight of easy pixels, which helps when positive pixels are rare (about 0.02 to 0.4 % of a tile in a ten-area sample). Dice loss [9] measures overlap. The values γ = 2 and α = 0.25 are those found best in [3] for object detection and were not tuned here. |
| Patches are drawn at random, with no preference for those that contain new buildings. | Tested | 63 % of the training patches already contain at least one new-building pixel, so drawing them more often adds little, and a 50 % share would lower it. The code can favour such patches; this is switched off (the default). |
| Images are not enlarged. | Tested | The challenge winners enlarged images 3 to 4 times and reported better results [2, §7]. A 2× enlargement lowered the validation F1 of B3 (20 epochs) from 30.5 to 29.1 %. |
| No flips or rotations are applied in training. | Tested | The code can apply the 8 flips and rotations of a square identically to both dates and the mask, and never swaps the dates, since swapping would turn construction into demolition. With them, the validation F1 was lower in all four comparisons: 27.8 against 30.5 % (B3, 20 epochs), 27.1 against 31.4 % (hybrid, 20 epochs), 29.8 against 33.4 % (B3, 60 epochs) and 28.5 against 33.5 % (hybrid, 60 epochs). |
| The probability cut-off is chosen on the validation areas, from 1,000 equal steps, and then frozen. Test areas are scored once, for B1, B3 and the hybrid, by `geochange/final_test.py`, which refuses a second scoring. | Rule of thumb (standard practice) | Prevents tuning to the test set. The epoch and the cut-off are both chosen on the validation areas, so validation scores are slightly optimistic. |
| Results are reported at pixel level: precision, recall, F1 and IoU (the overlap of predicted and true area divided by their combined area), summed over all patches of a set. Ignored pixels are left out. The official SpaceNet score is not used. | Our definition | The official score (SCOT) measures building tracking, a different task, so values are not comparable. For context, the baseline scored 0.17 and the winner 0.41 [2, Table 2]. A building-level score is not implemented yet (section 5). |

## 3. Results

### 3.1 Validation areas

Each value is one training run, with the cut-off chosen on the same areas.

| Model | Epochs | F1 (%) |
| --- | --- | --- |
| B1, image difference | none | 5.5 |
| B1, with brightness correction | none | 7.3 |
| B3, Siamese U-Net | 20 | 30.5 |
| Hybrid | 20 | 31.4 |
| B3, Siamese U-Net | 60 | 33.4 |
| Hybrid | 60 | 33.5 |

The two trained networks score far above image differencing. At 60 epochs B3 and the hybrid differ by 0.1 points, which is not a difference given one run each.

### 3.2 Test areas

The eight test areas were scored once, at the cut-offs fixed on the validation areas: 0.454 and 0.431 for B1 (without and with brightness correction), 0.868 for B3 and 0.265 for the hybrid. Scores are in %, over all pixels of the test areas.

| Model | Precision | Recall | F1 | IoU |
| --- | --- | --- | --- | --- |
| B1, image difference | 3.4 | 9.0 | 4.9 | 2.5 |
| B1, with brightness correction | 4.5 | 10.2 | 6.2 | 3.2 |
| B3, Siamese U-Net (60 epochs) | 34.6 | 20.2 | 25.5 | 14.6 |
| Hybrid (60 epochs) | 32.6 | 27.2 | 29.6 | 17.4 |

The hybrid scores 4.1 points above B3, but the difference comes from one area. In 1335E-1166N, which holds 36 % of the new-building pixels of the test areas, B3 reaches an F1 of 9.5 % and the hybrid 28.5 %. In the other seven areas the two networks differ by less than 3 points, and B3 is higher in five of them. Without that area the F1 is 31.1 % for B3 and 30.2 % for the hybrid. Eight areas and one run per network do not show that either network is better.

All methods score lower than on the validation areas: B3 by 7.9 points and the hybrid by 3.9 points. The scores of each area are in `reports/b3_e60/b3_e60_test_areas.csv` and `reports/h1_e60/h1_e60_test_areas.csv`.

## 4. Limits

- Only 8 areas are used for testing, so scores vary strongly between areas. One area holds 36 % of the new-building pixels and decides which network scores higher.
- Each setting was trained once, so small differences between models cannot be read as improvements.
- The median building covers about 10 pixels, and labels of small objects are noisy [1, §3.3]. Low pixel-level scores are expected: the best challenge result was 0.41 on the official score [2].
- The label-based month rule cannot see haze or shifted images; the cloud masks cover these only where a mask exists.
- Challenge results fall with latitude [2, §8.2], so areas are not equally easy.
- Demolition is not evaluated.

## 5. Open decisions

1. The size of mask above which a whole month is dropped.
2. The building-level evaluation, which does not exist in the code yet. Its match rule is either an intersection over union of at least 0.25, as in the challenge [2, §4], or the 30 % coverage used so far.

## References

1. A. Van Etten, D. Hogan, J. Martinez Manso, J. Shermeyer, N. Weir, R. Lewis. *The Multi-Temporal Urban Development SpaceNet Dataset.* CVPR 2021. arXiv:2102.04420.
2. A. Van Etten, D. Hogan. *The SpaceNet Multi-Temporal Urban Development Challenge.* Proceedings of Machine Learning Research 133:216–232, 2021 (NeurIPS 2020 Competition and Demonstration Track). arXiv:2102.11958.
3. T.-Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollár. *Focal Loss for Dense Object Detection.* ICCV 2017. arXiv:1708.02002.
4. A. Singh. *Digital change detection techniques using remotely-sensed data.* International Journal of Remote Sensing 10(6):989–1003, 1989.
5. K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016. arXiv:1512.03385.
6. O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015. arXiv:1505.04597.
7. R. Caye Daudt, B. Le Saux, A. Boulch. *Fully Convolutional Siamese Networks for Change Detection.* ICIP 2018. arXiv:1810.08462.
8. H. Chen, Z. Qi, Z. Shi. *Remote Sensing Image Change Detection with Transformers.* IEEE Transactions on Geoscience and Remote Sensing, 2021. arXiv:2103.00208.
9. F. Milletari, N. Navab, S.-A. Ahmadi. *V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation.* 3DV 2016. arXiv:1606.04797.
