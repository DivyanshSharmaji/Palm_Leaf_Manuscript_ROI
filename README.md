# 🌴 Palm-Leaf Manuscript Text-Line Segmentation

## 📖 Overview
This project uses a Swin-Unet model to segment text lines in old palm-leaf manuscript images. The notebook focuses on Malayalam text and produces masks that identify text regions. It also supports inference on images with different original sizes instead of forcing every image to one fixed output size.

The repository contains a notebook, a `predictions/` folder, and a PDF report. The README below is based on the notebook and repository file listing; the PDF report itself was not readable in the GitHub preview during this review.

## 💡 Motivation
Old palm-leaf manuscripts can be damaged, faded, or uneven. Separating text from the leaf background is a useful first step for later manuscript reading and preservation work.

## ✨ Features
- Uses a Swin-Unet-style segmentation network.
- Focuses on Malayalam palm-leaf manuscript text lines.
- Uses the LeafOCR-Line dataset described in the notebook.
- Handles three manuscript deterioration levels in the dataset.
- Produces binary masks for text regions.
- Supports inference while keeping the input image's original size.
- Saves prediction images and test-result information.

## 🧰 Tech Stack
- **Language:** Python
- **Environment:** Google Colab / Jupyter Notebook
- **Deep learning:** PyTorch
- **Model components:** Swin Transformer and `timm`
- **Tensor operations:** `einops`
- **Image augmentation:** `albumentations`
- **Numerical work:** NumPy

The notebook records these package versions: `timm==1.0.26`, `einops==0.8.2`, and `albumentations==2.0.8`. Other package versions should be taken from the runtime used for a new experiment.

## 🏗 Architecture
```mermaid
flowchart TD
    A[Input palm-leaf image] --> B[Image preparation]
    B --> C[Swin Transformer encoder]
    C --> D[Patch merging and feature stages]
    D --> E[Swin Transformer bottleneck]
    E --> F[Decoder with patch expansion]
    C --> G[Skip connections]
    G --> F
    F --> H[Text-region segmentation mask]
    H --> I[Original-size prediction output]
```

## 🔬 Methodology
1. Load Malayalam palm-leaf images and their text-region masks from the LeafOCR-Line dataset.
2. Prepare the images and apply the notebook's augmentation pipeline.
3. Pass image features through a hierarchical Swin Transformer encoder. The model uses window-based and shifted-window attention.
4. Process the encoded features through the transformer bottleneck.
5. Use the decoder, patch expansion, and skip connections to create a binary segmentation mask.
6. Evaluate the segmentation using Dice Similarity Coefficient (DSC) and Hausdorff Distance (HD).
7. Generate predictions without forcing every test image to a fixed final size.

## 📦 Installation
The notebook was recorded in a Google Colab environment with a T4 GPU. Open it in Colab or use a compatible local GPU environment.

A starting package setup is:

```bash
python -m pip install torch torchvision timm==1.0.26 einops==0.8.2 albumentations==2.0.8 numpy matplotlib
```

Download or obtain access to the LeafOCR-Line dataset and update the Drive or local paths used in the notebook. The dataset is not included in the repository listing.

## ▶️ Execution
1. Open `SwinUnet_PalmLeaf_Segmentation.ipynb` in Google Colab.
2. Select a GPU runtime.
3. Mount Google Drive if you use the notebook's default Drive-based paths.
4. Update the dataset, checkpoint, and output paths.
5. Run the notebook cells in order.
6. Review the generated masks and saved files in `predictions/` or the configured output folder.

## 📊 Results
The recorded notebook test output reports:

| Measure | Recorded value |
| --- | ---: |
| Dice Similarity Coefficient (DSC) | 0.8266 |
| Hausdorff Distance (HD95) | 8.58 pixels |
| Test loss | 0.2987 |

These values are copied from the saved notebook output and are not a guarantee of performance on a new run. The notebook also shows empty-slice warnings and missing values for some deterioration-level subgroup summaries. Re-run the evaluation and check each subgroup before making a broader performance claim.

## 🔮 Future Improvements
- Add a requirements file with all package versions.
- Document the dataset download and folder layout.
- Add a few input, ground-truth, and predicted-mask examples.
- Fix empty-subgroup handling in the evaluation code.
- Report metrics separately for each deterioration level with sample counts.
- Add model checkpoint links and a reproducible training configuration.
- Test on additional manuscripts and scripts.
