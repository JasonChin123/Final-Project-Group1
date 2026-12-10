# Final-Project-Group1: 12-Lead ECG Classification on PTB-XL

This repository contains all deliverables and code for our group project on classifying 12-lead electrocardiogram (ECG) recordings from the PTB-XL dataset (`v1.0.1`) across five diagnostic superclasses (`NORM`, `MI`, `STTC`, `CD`, and `HYP`).
---

## Repository Structure

```text
Final-Project-GroupX/
├── README.md                        # Main repository guide (this file)
├── Group-Proposal/                  # Group proposal (Word + PDF)
├── Final-Group-Project-Report/      # Final group report (Word + PDF)
├── Final-Group-Presentation/        # Group presentation slides (PowerPoint + PDF)
├── Code/                            # All group project scripts, notebooks, and code README
│   ├── README.md                    # Execution order and script descriptions
│   ├── dataloader.py                # Data loading and patient-separated fold split
│   ├── model.py                     # 1D, sequential, and 2D model architectures
│   ├── train.py                     # Model training and validation checkpointing
│   ├── metrics.py                   # Evaluation metrics (AUC, PR-AUC, F1, accuracy)
│   ├── test_models.py               # Multi-model training/comparison pipeline
│   ├── ml_baselines.py              # Feature extraction and classical ML baselines
│   ├── TestModels.ipynb             # Notebook with saved experiment runs/results
│   └── app.py                       # Streamlit demo app
└── firstname-lastname-individual-project/   # Individual member submissions (one folder per member)
    ├── Individual-Final-Project-Report/     # Individual report saved as firstname-lastname-final-project.pdf
    └── Code/                                # Code written for that member's portion of the project
