# CLIP Zero-Shot Evaluation: Drone vs Bird

## Overview
This implementation evaluates the zero-shot image classification performance of OpenAI CLIP (ViT-B/32) on a dataset of 110 images containing drones and birds.

## My Contribution
I evaluated CLIP using two different prompt formats to compare their effect on classification accuracy:

1. **Basic prompts:** `drone`, `bird`
2. **Descriptive prompts:** `a photo of a drone`, `a photo of a bird`

The model classified each image by comparing its visual features with the text prompts. No model fine-tuning was performed.

## Dataset
- Total images: 110
- Drone images: 55
- Bird images: 55
- Dataset labels were assigned using filename conventions.
- The evaluation covers only drone and bird classes; no background class was included.

## Results

| Metric | Basic Prompts | Descriptive Prompts |
|---|---:|---:|
| Accuracy | 49.09% | 71.82% |
| Correct Predictions | 54/110 | 79/110 |

Descriptive prompts improved accuracy by **22.73 percentage points** compared with basic prompts.

## Conclusion
The experiment shows that descriptive prompts improved CLIP's zero-shot classification performance on this dataset. This highlights how prompt wording can affect the model's predictions.

## Files
- `01_zero_shot_clip.ipynb` — Notebook containing the evaluation implementation and results.
- `clip_110_image_final_results.csv` — CSV file containing predictions and confidence scores for all 110 images.

## Limitations
- Evaluation was performed on a small dataset of 110 images.
- Only two classes (drone and bird) were evaluated.
- Results may vary on other datasets and image conditions.
