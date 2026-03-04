# NDN Intrusion Detection using Deep Learning

This project implements a **hybrid deep learning ensemble system** for detecting network attacks in **Named Data Networking (NDN)**.

## Project Overview

The system analyzes network traffic sequences and predicts whether the traffic represents **normal activity or an attack**.

It combines multiple deep learning models and an ensemble meta-learner to improve detection performance.

## Models Used

### Tier 1 – Base Models
- BiLSTM with Attention
- BiGRU
- 1D CNN

### Tier 2 – Meta Learner
- XGBoost stacking ensemble

## Features Used

The following features were extracted from the NDN dataset:

- InInterests
- OutData
- Loss
- NumberOfPitEntries
- ISR (Interest Satisfaction Ratio)

## Pipeline

```
NDN Dataset
     ↓
Data Preprocessing
     ↓
Feature Engineering
     ↓
Sequence Generation
     ↓
Deep Learning Models
     ↓
Stacking Ensemble (XGBoost)
     ↓
Final Attack Prediction
```

## Technologies

- Python
- TensorFlow / Keras
- Scikit-learn
- XGBoost
- Pandas
- NumPy
- Matplotlib
- Seaborn

## How to Run

```bash
pip install -r requirements.txt
python src/train.py
```

## Future Improvements

- Transformer-based traffic models
- Real-time intrusion detection
- Deployment as API or dashboard
