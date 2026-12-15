# CKD AI research demo

Persian Gradio application for a research/educational CKD prediction demonstration.

At startup the app downloads the shared Google Drive ZIP, extracts ckd_model.joblib,
checks its SHA-256 hash, and loads it with scikit-learn 1.6.1.

The Google Drive file must be accessible to anyone with the link.

This is not a clinically validated diagnostic device and must not be used for clinical decisions.
