# Case Study: Teaching a Computer to Read Rock, Paper, Scissors

Start with **`Hook.pdf`** for your mission, then read **`Rubric.pdf`** for the full task and success criteria.

## Content Summary
This case study asks you to train an image classifier that recognizes rock, paper, and scissors hand gestures from photos of people it has never seen before. The data is already prepared for you: 4,500 hand images (1,500 per gesture) from 2,422 different people, cropped from the HaGRID hand-gesture dataset [1], [2] and split into training, validation, and test sets **by person**, so no one appears in more than one set. Your job is to build and train the model, evaluate it on the test set, and explain your results. If you finish, you can plug your model into a live webcam rock-paper-scissors game.

## Repository Contents
- `Hook.pdf` – your mission
- `Rubric.pdf` – the task, deliverables, and success criteria
- `DATA/`
  - `rps_data/` – the 4,500 hand images in `rock/`, `paper/`, and `scissors/` folders, plus one metadata CSV per gesture
  - `rps_manifest.csv` – one row per image: file path, label, person ID, and **which split it belongs to** (`train`, `val`, `test`)
  - `split_summary.csv` – number of images and people in each split
  - `brightness_distributions.png`, `relative_hand_area_distributions.png` – exploratory plots of the data
  - `README.md` – data source, data dictionary, license, and ethics
- `SCRIPTS/`
  - `model.py` – **starter code for you to complete** (data loading and evaluation are done; model building and training are marked `TODO`)
  - `preprocess.py` – how the dataset was checked and split (already run; optional to re-run)
  - `eda.py` – how the images were downloaded and cropped from HaGRID (already run; **not needed**, and it downloads from slow servers)
  - `eda_plots.py` – makes the exploratory plots
  - `rps_game.py`, `game_logic.py`, `gesture_classifier.py` – optional live webcam game that uses your trained model
- `SUPPLEMENTAL/` – background reading: a transfer learning tutorial and the MobileNetV2 paper
- `requirements.txt` – exact package versions
- `LICENSE`

## Setup
**Use Python 3.12 or 3.13.** TensorFlow 2.21 does not support Python 3.14, so installing on 3.14 will fail. Check your version with `python3 --version`.

1. Clone or download this repository and open a terminal **in the top-level folder** (the one containing `DATA/` and `SCRIPTS/`).
2. (Recommended) Create a virtual environment:
   ```
   python3.13 -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   ```
3. Install the packages:
   ```
   pip install -r requirements.txt
   ```

**No compatible Python?** Use Google Colab instead. It already has TensorFlow and a free GPU, which also makes training much faster. Upload or clone this repository into Colab and run the scripts from the repository's top-level folder.

## Instructions
1. **Read the data documentation** in `DATA/README.md` and look at a few images in `DATA/rps_data/`.
2. **(Optional) Check the split** by running:
   ```
   python3 SCRIPTS/preprocess.py
   ```
   Expected output ends with these split sizes: train 3,177 images (1,694 people), val 694 (364 people), test 629 (364 people).
3. **Complete the `TODO` sections in `SCRIPTS/model.py`** (see the rubric and the `SUPPLEMENTAL/` readings).
4. **Train and evaluate** your model:
   ```
   python3 SCRIPTS/model.py
   ```
   The first line printed should be `Images - train: 3177, val: 694, test: 629`. At the end, the script prints your test accuracy, per-gesture recall, a majority-class baseline (about 0.356), and whether you met each goal. It saves `OUTPUT/rps_model.keras`, `OUTPUT/classification_report.csv`, and `OUTPUT/confusion_matrix.png`.
   - Training on a laptop CPU can take 20+ minutes; Colab with a GPU is much faster.
5. **(Optional bonus) Play the live game** with your trained model (needs a webcam; run on your own computer, not Colab):
   ```
   python3 SCRIPTS/rps_game.py
   ```

## Common Problems
- **`pip install tensorflow` fails:** you are probably on Python 3.14. Use 3.12 or 3.13, or Colab.
- **`command not found: python`:** use `python3` (and `pip3`) instead.
- **`FileNotFoundError` for `DATA/rps_manifest.csv`:** run the scripts from the top-level folder, not from inside `SCRIPTS/`.
- **`NotImplementedError: TODO`:** this is expected until you fill in the `TODO` sections of `model.py`.
- **The game can't find the model:** train the model first so `OUTPUT/rps_model.keras` exists.

## References
[1] A. Nuzhdin, A. Nagaev, A. Sautin, A. Kapitanov, and K. Kvanchiani, "HaGRIDv2: 1M Images for Static and Dynamic Hand Gesture Recognition," arXiv:2412.01508, 2024. [Online]. Available: https://www.alphaxiv.org/abs/2412.01508

[2] A. Kapitanov, K. Kvanchiani, A. Nagaev, R. Kraynov, and A. Makhliarchuk, "HaGRID – HAnd Gesture Recognition Image Dataset," GitHub repository, 2022. [Online]. Available: https://github.com/hukenovs/hagrid

[3] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, "MobileNetV2: Inverted residuals and linear bottlenecks," in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2018, pp. 4510–4520, doi: 10.1109/CVPR.2018.00474.

## Acknowledgements
This case study is based on DS 4002 Project 3 by Group 2 (Sritha Alluri, Hayden Robinette, Eileen Kopp). The image data comes from HaGRID and is used under the CC BY-SA 4.0 license.
