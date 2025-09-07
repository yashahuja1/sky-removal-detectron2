# Sky Removal from COCO Images Using Detectron2 Panoptic Segmentation

## Project Overview

This project implements an automated pipeline to detect and remove the sky region from images in the COCO Stuff 2017 validation dataset. It uses Facebook’s Detectron2 panoptic segmentation model to identify the sky pixels, crops the sky portion from each image, and saves the resulting cropped images.

---

## Implementation Details

1. **Dataset Preparation:**
   - Download COCO Stuff 2017 validation images and stuff annotations from the official COCO dataset website.
   - Load the stuff annotations JSON using `pycocotools` to filter images containing the category "sky" (identified by the category name "sky" in Detectron2 panoptic model metadata).

2. **Model Setup:**
   - Use Detectron2’s panoptic segmentation model `panoptic_fpn_R_101_3x` from the model zoo.
   - Configure the model to run on CPU for broad compatibility or GPU if available.

3. **Sky Detection and Mask Extraction:**
   - Run panoptic segmentation inference on each filtered image.
   - Extract the sky mask by identifying segments corresponding to the sky category (`"sky"`).
   - The mask is built by combining pixels belonging to the detected sky segments.

4. **Image Cropping:**
   - For each image, find the lowest pixel row containing sky pixels.
   - Crop the image to remove all pixels above this row, effectively removing the sky.

5. **Output:**
   - Save the cropped images to a specified output folder.
   - Visualize and verify results with example images showing original, sky mask, and cropped images side-by-side.

---

## Installation Guide

Ensure you have Python 3.8 to 3.10 installed for compatibility.

1. Install required Python packages:

- pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu117
- pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu117/torch2.0/index.html
- pip install pycocotools opencv-python matplotlib


2. Download the required COCO data:

- mkdir -p data/coco
- wget http://images.cocodataset.org/zips/val2017.zip -O data/coco/val2017.zip
- unzip -q data/coco/val2017.zip -d data/coco/
- wget http://images.cocodataset.org/annotations/stuff_annotations_trainval2017.zip -O data/coco/stuff_ann.zip
- unzip -q data/coco/stuff_ann.zip -d data/coco/


---

## Usage

- Open and run the Jupyter Notebook file `sky_removal_project.ipynb`.
- The notebook performs the complete project workflow, including:
  - Loading COCO Stuff annotations.
  - Filtering images containing sky.
  - Setting up Detectron2 panoptic segmentation.
  - Running inference to detect sky pixels.
  - Cropping out the sky region from images.
  - Saving the cropped images to the output directory.
- Visualization of original images, sky masks, and cropped images is provided interactively within the notebook.


---

## Example Visualization

The output includes:
- Original image.
- Binary sky mask from panoptic segmentation.
- Cropped image after sky removal.

![alt text](image.png)

---

## Notes

- The implementation runs on CPU by default; for faster processing, use a GPU by setting `cfg.MODEL.DEVICE = "cuda"` if available.
- Uses the pre-trained `panoptic_fpn_R_101_3x` model from Detectron2’s model zoo.
- Tested on Python 3.10 and PyTorch 2.0 with CUDA 11.7.

