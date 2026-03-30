# Ransomware Detection (Gradient Boosting)

This project trains a binary classifier in Python to predict:

- `0` = benign process
- `1` = ransomware process

It uses `GradientBoostingClassifier` from scikit-learn.

## Feature Order

Your model input vector must follow this exact order:

1. `entropy_avg`
2. `file_write_count`
3. `file_rename_count`
4. `high_entropy_writes`
5. `extension_changes`
6. `directory_scan_count`
7. `honeyfile_touched`

## Train

Prepare a CSV with all 12 feature columns and one label column (default name: `label`).

```bash
python train_model.py --data your_dataset.csv --label-col label --model-out ransomware_gbt.joblib
```

## Predict One Sample

```bash
python predict_sample.py --model ransomware_gbt.joblib --features '[7.2,95,10,18,8,21,1]'
```
