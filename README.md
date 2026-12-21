# CLIP Zero-Shot Image Classification: Drone vs Bird vs Background

## Overview

This project evaluates the zero-shot image classification performance of OpenAI CLIP (ViT-B/32) on three classes: drone, bird and background. It also builds a text-to-image search tool and a Gradio demo, and tests how low-resolution images affect accuracy and false positives.

No model training or fine-tuning was performed.

## Project Information

| | |
|---|---|
| **Course** | CS417 Semester Project, Fall 2026 (Instructor: Dr. Zirak Khan) |
| **Group** | G4 |
| **Members** | Yahya Iqbal, Ayaan Hassan Khan, Muska |
| **Paper implemented** | Radford et al., *Learning Transferable Visual Models From Natural Language Supervision* (CLIP), ICML 2021 |
| **Paper presented** | Hendrycks et al., *Measuring Massive Multitask Language Understanding* (MMLU), ICLR 2021 |

## Objectives

- Classify images as drone, bird or background using CLIP without training.
- Compare prompt styles: a bare label, "a photo of a [class]" and detailed descriptions.
- Search images with typed descriptions (text-to-image retrieval).
- Compare accuracy and false positives at original, 64px and 32px resolution.
- Show the model in a Gradio demo with a prediction and a view of its internals.

## Dataset

The reported results use 226 labelled images:

| Class | Number of Images |
|---|---:|
| Drone | 95 |
| Bird | 95 |
| Background | 36 |
| **Total** | **226** |

- 146 original images (55 drone, 55 bird, 36 background) and 80 images (40 drone, 40 bird) taken with a fixed random seed from the Kaggle dataset [harshwalia/birds-vs-drone-dataset](https://www.kaggle.com/datasets/harshwalia/birds-vs-drone-dataset).
- The background images come from a separate aerial landscape dataset.
- Labels come from file names: `20190925...` or `drone...` is drone, `V_BIRD...` or `bird...` is bird, and numbers or `bg...` is background.
- Low-resolution versions (64px and 32px) are created inside the notebook from the same images.
- Image folder on Google Drive: [cs417_images](https://drive.google.com/drive/folders/11mTm52tk4Yw3ktJNFkCJsiEGIezpX6jN)

## Methodology

CLIP compares the image with the text of each class prompt, and the class with the most similar prompt is the prediction. Four prompt styles were tested:

| Prompt style | Drone | Bird | Background |
|---|---|---|---|
| Bare label | drone | bird | background |
| "a photo of a" | a photo of a drone | a photo of a bird | a photo of a background |
| Improved | an unmanned aerial vehicle flying in the sky | a bird flying in the sky | an aerial landscape showing roads, buildings, forests and fields with no drone or bird |
| Sky-aware | an unmanned aerial vehicle flying in the sky | a bird flying in the sky | an empty sky or landscape with no drone or bird |

Each style was tested at three resolutions: original, 64px and 32px. The low-resolution images are shrunk to a square.

## Experimental Results

### Accuracy (%)

Always guessing the biggest class would score 42.04%.

| Resolution | Bare label | "a photo of a" | Improved | Sky-aware |
|---|---:|---:|---:|---:|
| Original | 55.75 | 64.60 | **72.57** | 64.60 |
| 64px | 49.56 | 46.90 | **67.70** | 52.65 |
| 32px | 39.38 | 34.07 | **53.98** | 29.65 |

### False Positives

Number of images wrongly predicted as each class, out of 226 labelled images.

| Resolution | Prompt | Drone | Bird | Background |
|---|---|---:|---:|---:|
| Original | Bare label | 73 | 10 | 17 |
| Original | "a photo of a" | 55 | 2 | 23 |
| Original | Improved | 46 | 14 | 2 |
| 64px | Bare label | 69 | 5 | 40 |
| 64px | "a photo of a" | 71 | 2 | 47 |
| 64px | Improved | 66 | 2 | 5 |
| 32px | Bare label | 40 | 11 | 86 |
| 32px | "a photo of a" | 43 | 3 | 103 |
| 32px | Improved | 69 | 27 | 8 |

The full results, including the sky-aware prompts, are in [`results/results.csv`](results/results.csv).

### Key Observations

- The improved prompts give the best accuracy at every resolution.
- "a photo of a" beats the bare label at full resolution (64.60% against 55.75%) but not at 64px or 32px.
- With the improved prompts, accuracy falls from 72.57% at full size to 67.70% at 64px and 53.98% at 32px.
- At 32px the simple prompts predict "background" far too often (86 and 103 false positives).
- The sky-aware prompts at 32px (29.65%) score below the 42.04% of always guessing the biggest class.

The notebook also has extra analysis cells: per-class precision and recall, a check on the 80 newer Kaggle images that were not used to write the prompts, and a crop-first low-resolution test.

## Text-to-Image Search

The notebook searches all images with a typed description. CLIP ranks the images by how closely they match the text. Example queries: "a drone in the sky", "a bird flying" and "roads and buildings from above".

## Gradio Demo

The demo has two tabs:

- **Classify:** upload an image, choose a prompt style and a resolution. It shows the prediction, a table of the similarity of the image to each prompt (the view of the model's internals), and the image as CLIP sees it.
- **Search:** type a description and see the closest images.

## Conclusion

Prompt wording and image resolution both have a large effect on CLIP's zero-shot accuracy. Detailed prompts work best, and every prompt style loses accuracy as the images get smaller, with the simple prompts failing the most at 32px.

## Limitations

- The improved prompts were written after seeing results on the original 146 images, and the background prompt describes the background images, so those scores are probably too optimistic.
- The dataset is small and unbalanced: 36 background images against 95 drones and 95 birds.
- The background images come from a different dataset, so CLIP may partly be telling the sources apart.
- Many original files share the same file name prefix, so they are probably frames from the same videos.
- The 64px and 32px images are squashed into a square, while the original images are centre-cropped. The notebook has a crop-first test to check this effect.
- Only one model (CLIP ViT-B/32) was tested.
- The demo's probabilities come from a softmax over a few prompts and are not calibrated confidence.

## Repository Structure

- `notebooks/G4_CLIP_final.ipynb`: main notebook (classification, resolution tests, search and Gradio demo).
- `notebooks/01_zero_shot_clip.ipynb` and `notebooks/01-zero-shot-clip-ayan-3.ipynb`: earlier notebooks for the 146-image baseline.
- `results/results.csv`: accuracy and false positives from the final notebook.
- `README_CLIP_EVALUATION.md`: write-up of the 146-image baseline, which used different images and slightly different prompts.
- `requirements.txt`: Python packages.

## How to Run

1. Open `notebooks/G4_CLIP_final.ipynb` in Google Colab.
2. Set the runtime to GPU (T4).
3. Put the images in a Google Drive folder named `cs417_images`, or change `DATA` in the first code cell. Results are saved to `cs417_results` in the same Drive.
4. Run all cells from top to bottom. The last cell starts the Gradio demo and prints a public link.

To install the packages outside Colab, run `pip install -r requirements.txt`.

## Technologies Used

- Python
- PyTorch
- Hugging Face Transformers (CLIP, `openai/clip-vit-base-patch32`)
- Gradio
- Pandas
- Scikit-learn
- Matplotlib
- Google Colab

## AI-Use Disclosure

We used Claude (Anthropic) to review and extend the notebook (extra analysis cells and the Gradio demo layout), to explain results and to draft this README. The numbers above are copied from the notebook's saved results.

## References

- Radford et al., 2021. Learning Transferable Visual Models From Natural Language Supervision (CLIP). https://arxiv.org/abs/2103.00020
- Hendrycks et al., 2021. Measuring Massive Multitask Language Understanding (MMLU). https://arxiv.org/abs/2009.03300
- Hugging Face Transformers: https://huggingface.co/docs/transformers
- Gradio: https://www.gradio.app
- Kaggle dataset, harshwalia/birds-vs-drone-dataset: https://www.kaggle.com/datasets/harshwalia/birds-vs-drone-dataset
