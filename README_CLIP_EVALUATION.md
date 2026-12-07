# CLIP Zero-Shot Image Classification: Drone vs Bird vs Background

## Overview

This implementation evaluates the zero-shot image classification performance of OpenAI CLIP (ViT-B/32) on a dataset containing three classes: drone, bird, and background.

The experiment compares different text prompt strategies to investigate how prompt wording affects CLIP's classification accuracy.

## My Contribution

I implemented and evaluated the following:

- Loaded the pretrained CLIP ViT-B/32 model.
- Prepared a three-class image dataset.
- Performed zero-shot image classification without fine-tuning.
- Compared three different prompt strategies.
- Evaluated predictions using accuracy, precision, recall, and F1-score.
- Generated confusion matrices.
- Exported image-level predictions and confidence scores into CSV files.

## Dataset

The evaluation contains 146 images:

| Class | Number of Images |
|---|---:|
| Drone | 55 |
| Bird | 55 |
| Background | 36 |
| **Total** | **146** |

Labels were assigned using filename conventions:

- `20190925` → Drone
- `V_BIRD` → Bird
- Numeric filenames such as `001.jpg` → Background

The background images were collected separately from an aerial landscape dataset.

## Methodology

The pretrained CLIP ViT-B/32 model was evaluated using three prompt strategies.

### 1. Basic Prompts

- `drone`
- `bird`
- `background`

### 2. Descriptive Prompts

- `a photo of a drone`
- `a photo of a bird`
- `a photo of an outdoor scene with no drone or bird`

### 3. Improved Prompts

- `an unmanned aerial vehicle flying in the sky`
- `a bird flying in the sky`
- `an aerial landscape showing roads, buildings, forests and fields with no drone or bird`

For each image, CLIP compared its visual features with the text features of the candidate prompts. The prediction was selected based on the highest similarity score.

No model training or fine-tuning was performed.

## Experimental Results

### Accuracy Comparison

| Prompt Strategy | Accuracy |
|---|---:|
| Basic Prompts | 32.88% |
| Descriptive Prompts | 45.89% |
| Improved Prompts | **60.27%** |

The improved prompts achieved the highest accuracy, increasing performance by 27.40 percentage points compared with basic prompts.

### Improved Prompt Classification Report

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Drone | 0.48 | 0.75 | 0.59 |
| Bird | 0.46 | 0.20 | 0.28 |
| Background | 0.97 | 1.00 | 0.99 |
| **Macro Average** | **0.64** | **0.65** | **0.62** |
| **Weighted Average** | **0.59** | **0.60** | **0.57** |

### Key Observations

- Improved prompts achieved the best overall accuracy.
- All 36 background images were correctly classified using improved prompts.
- Drone recall reached 75%.
- Bird recall remained low at 20%, indicating difficulty distinguishing birds from other classes.
- Prompt wording had a significant impact on CLIP's zero-shot classification performance.

## Conclusion

The experiment demonstrates that prompt engineering can improve CLIP's zero-shot image classification performance.

Among the three tested strategies, improved prompts achieved the highest accuracy of 60.27% on the 146-image dataset.

However, the model still struggles with bird classification, showing that prompt improvements do not guarantee equally strong performance across all classes.

## Limitations

- The evaluation uses a relatively small dataset of 146 images.
- The dataset contains only three classes.
- The number of background images is lower than the other two classes.
- Background images were obtained from a separate aerial landscape dataset, which may introduce differences in image distribution.
- The improved background prompt closely describes the background dataset's visual content, so its strong performance may not generalize to other background datasets.
- CLIP was evaluated without fine-tuning.
- Confidence scores are relative to the candidate prompts and should not be interpreted as calibrated probabilities.

## Files

- `01_zero_shot_clip.ipynb` — Notebook containing the CLIP implementation, experiments, and evaluation.
- `clip_146_image_3class_results.csv` — Predictions and confidence scores for all 146 images.
- `clip_3class_prompt_comparison.csv` — Accuracy comparison across the three prompt strategies.

## Technologies Used

- Python
- PyTorch
- OpenAI CLIP
- ViT-B/32
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Kaggle Notebooks
