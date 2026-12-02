# CLIP on Drone, Bird and Background Images

**Course:** CS417 Semester Project, Fall 2026 (Instructor: Dr. Zirak Khan)
**Group:** G4
**Members:** Yahya Iqbal, Ayaan Hassan Khan, Muska

## Papers
- **Implemented:** *Learning Transferable Visual Models From Natural Language Supervision* (Radford et al., ICML 2021), CLIP
- **Presented:** *Measuring Massive Multitask Language Understanding* (Hendrycks et al., ICLR 2021), MMLU

## What this project does
We use a pretrained CLIP model (no training) to:
1. Classify images as drone, bird or background (zero-shot).
2. Compare prompt styles: bare label vs "a photo of a [class]".
3. Search images using typed descriptions (text-to-image retrieval).
4. Test how low-resolution images change accuracy and false positives.

## Results
| Experiment | Accuracy | Notes |
|---|---|---|
| Bare label | [ ]% | |
| "a photo of a [class]" | [ ]% | |
| Low-res 64px | [ ]% | |
| Low-res 32px | [ ]% | |

[Add 1-2 sentences on the main finding and a screenshot of the search demo.]

## Repository structure
```
notebooks/      Colab notebooks
data/           Sample images (full dataset on Google Drive: [link])
requirements.txt
README.md
```

## How to run
1. Open `notebooks/[main_notebook].ipynb` in Google Colab.
2. Set Runtime to GPU (T4).
3. Mount Google Drive and set the dataset path.
4. Run all cells from top to bottom.

Install dependencies: `pip install -r requirements.txt`

## Dataset
- Classes: drone, bird, background
- [N] images total, plus low-resolution versions
- Source: [own photos / public datasets, with links]


## Limitations
[Fill in near the end: small dataset, prompt sensitivity, low-res failures, etc.]

## AI-use disclosure
We used [Claude] for [explaining the paper, drafting code, etc.]. All code was reviewed and understood by the group.

## References
- Radford et al., 2021. CLIP. https://arxiv.org/abs/2103.00020
- Hendrycks et al., 2021. MMLU. https://arxiv.org/abs/2009.03300
- Hugging Face Transformers: https://huggingface.co/docs/transformers
- [Add every tutorial, repo and dataset you use]
