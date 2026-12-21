# CLIP on Drone, Bird and Background Images

**Course:** CS417 Semester Project, Fall 2026 (Instructor: Dr. Zirak Khan)
**Group:** G4
**Members:** Yahya Iqbal, Ayaan Hassan Khan, Muska

## Papers
- **Implemented:** *Learning Transferable Visual Models From Natural Language Supervision* (Radford et al., ICML 2021), CLIP
- **Presented:** *Measuring Massive Multitask Language Understanding* (Hendrycks et al., ICLR 2021), MMLU

## What this project does
We use a pretrained CLIP model (ViT-B/32, **no training or fine-tuning**) to:
1. Classify images as **drone**, **bird** or **background** (zero-shot).
2. Compare three prompt styles: basic labels, descriptive prompts, and improved prompts.
3. Report accuracy, precision, recall, F1 and confusion matrices, and save every prediction to CSV.

## Results (146 images)

| Prompt strategy | Prompts used | Accuracy |
|---|---|---:|
| Basic | `drone`, `bird`, `background` | 32.88 % |
| Descriptive | `a photo of a drone`, `a photo of a bird`, `a photo of an outdoor scene with no drone or bird` | 45.89 % |
| Improved | `an unmanned aerial vehicle flying in the sky`, `a bird flying in the sky`, `an aerial landscape showing roads, buildings, forests and fields with no drone or bird` | **60.27 %** |

Improved prompts gave +27.40 percentage points over basic prompts.

**Improved prompts, confusion matrix** (rows = actual, columns = predicted):

| | drone | bird | background |
|---|---:|---:|---:|
| drone | 41 | 13 | 1 |
| bird | 44 | 11 | 0 |
| background | 0 | 0 | 36 |

**Improved prompts, per class:**

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| Drone | 0.48 | 0.75 | 0.59 |
| Bird | 0.46 | 0.20 | 0.28 |
| Background | 0.97 | 1.00 | 0.99 |
| Macro average | 0.64 | 0.65 | 0.62 |

**Main findings**
- Prompt wording changes accuracy a lot: the same model and images go from 32.88 % to 60.27 %.
- With basic prompts, many images are called "drone" (103 of 146 predictions).
- Background becomes perfect (36/36) with the improved prompt, but that prompt describes the background dataset's own content (roads, buildings, forests, fields), so this result may not carry over to other backgrounds.
- Birds are the weak class: 44 of 55 birds are predicted as drones (recall 0.20).
- Wrong predictions have similar confidence to right ones (mean 0.70 vs 0.79), so CLIP's confidence does not show when it is wrong.

## Dataset
- **Total:** 146 images. Drone 55, bird 55, background 36.
- **Labels** come from filenames: `20190925...` = drone, `V_BIRD...` = bird, numeric names such as `001.jpg` = background.
- Background images come from a separate aerial landscape dataset.
- Kaggle dataset used by the notebook: `ayankhann123/3-class-ds`.
- Original sources: [add the links to the drone, bird and aerial landscape datasets].

## Repository structure
```
notebooks/
  01-zero-shot-clip-ayan-3.ipynb          main notebook (146 images, three prompt sets)
  01_zero_shot_clip.ipynb                 first test on 9 sample images (bare vs "a photo of a")
  clip_146_image_3class_results.csv       prediction and confidence for each image, all three prompt sets
  clip_3class_prompt_comparison.csv       accuracy of the three prompt sets
README.md
README_CLIP_EVALUATION.md                 detailed write-up of the 146-image evaluation
requirements.txt
```

## How to run (Kaggle)
1. On Kaggle, create a new notebook and import `notebooks/01-zero-shot-clip-ayan-3.ipynb`.
2. Add the dataset `3-class-ds` as an input.
3. In Settings, choose **GPU (T4)** and turn **Internet on** (needed to install CLIP from GitHub).
4. Run cell 2 to check the dataset path and that it finds 146 images. If the path differs from `/kaggle/input/datasets/ayankhann123/3-class-ds`, update `dataset_path`.
5. Run all cells. The CSV files are written to `/kaggle/working`.

Install dependencies elsewhere with `pip install -r requirements.txt` and `pip install git+https://github.com/openai/CLIP.git`.

## Method (short)
For each image, CLIP encodes the image and the three text prompts, normalises the features, and takes the dot products (scaled by 100, then softmax). The class with the highest score is the prediction. No weights are updated.

## Limitations
- Small dataset (146 images) and only three classes; background has fewer images (36) than drone and bird (55 each).
- The improved prompts were written after looking at results on these same 146 images, so 60.27 % is not a held-out result.
- Classes come from different source datasets, so CLIP may partly separate image style and source, not only the object.
- Birds are mostly predicted as drones.
- CLIP confidence scores are relative to the three prompts and are not calibrated probabilities.
- **Not done in this submission:** the low-resolution test (64 px and 32 px) and text-to-image search. [Delete this line if you add them.]

## AI-use disclosure
We used Claude to help explain the papers and to review the notebook and results. [Edit this line to say exactly what each member used AI for.] All code was run by us and checked by the group.

## References
- Radford et al., 2021. *Learning Transferable Visual Models From Natural Language Supervision* (CLIP). https://arxiv.org/abs/2103.00020
- Hendrycks et al., 2021. *Measuring Massive Multitask Language Understanding* (MMLU). https://arxiv.org/abs/2009.03300
- OpenAI CLIP code: https://github.com/openai/CLIP
- Hugging Face Transformers: https://huggingface.co/docs/transformers
- [Add the three dataset sources]
