# Polymer sensor machine-learning papers: code and results

Code, Google Colab notebooks, and result tables/figures for four papers by Abhishek Kumar and co-authors
(School of Computer Science and Engineering, Sandip University, Madhubani, India).

| Folder | Paper |
|---|---|
| `paper1_polymer_morphology/` | Deep Learning for Polymer Morphology Analysis: Physics-Based Training Data, Morphology Classification, Phase Segmentation and Domain-Size Estimation in Polymer Blends and Block Copolymers |
| `paper2_edge_iot_polymer_sensors/` | Edge IoT framework for conducting-polymer gas-sensor arrays (simulator and UCI drift data) |
| `paper3_generative_multimodal/` | Generative and Multimodal Deep Learning for Cross-Sensitivity Compensation and Drift Calibration in Flexible Polymer Sensor Arrays |
| `paper4_post_quantum_nodes/` | Lightweight Post-Quantum Cryptographic Authentication and Data Integrity for Wearable and Biomedical Polymer Sensor Nodes |

## How to run
Open the notebook in each folder in Google Colab and choose Runtime > Run all. Each notebook is divided into numbered
sections, prints progress, saves its results after every section (optionally to Google Drive), and can be paused and resumed.
`code/` folders (Papers 3 and 4) hold the same sections as plain Python scripts (`run_all.py`).

## Data
* Papers 1, 3 (main experiments) and 4 need no outside data: the data come from the simulators in the code.
* Papers 2 and 3 (public-data test) use the *Gas Sensor Array Drift Dataset at Different Concentrations*
  (Vergara et al.), UCI Machine Learning Repository, dataset 270:
  https://archive.ics.uci.edu/dataset/270/gas+sensor+array+drift+dataset+at+different+concentrations
  The notebooks download it automatically. It is **not** copied into this repository; please follow the terms on the UCI page
  and cite Vergara et al. (2012) and Rodriguez-Lujan et al. (2014).

## Results
`results/` in each folder holds the tables and figures used in the paper. Timings in Paper 4 depend on the machine used.

## Licence
Code: MIT (see `LICENSE`). Results and figures: CC BY 4.0.

## Citation
Add the paper citation and the Zenodo DOI here after publication.
