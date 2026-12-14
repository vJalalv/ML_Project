
# Machine Learning Project

This project implements machine learning techniques across three types of data: numerical, image, and text data.

A unified Streamlit GUI allows users to interact with trained models and make predictions without retraining.

## Project Overview

| Part | Task | Models |
|---|---|---|
| A | Medical Insurance Cost Prediction | Linear Regression, KNN |
| B | Animal Image Classification | Logistic Regression, KNN, K-Means |
| C | SMS Spam Detection | Logistic Regression, Linear SVM |

## Methodology

- Data cleaning and preprocessing
- Feature extraction and scaling
- Train/Validation/Test split (70%/15%/15%)
- Model training and hyperparameter tuning
- Model evaluation and comparison
- Model saving and GUI integration

## Part A - Numerical Regression

Predict medical insurance charges based on age, BMI, gender, smoking status, number of children, and region.

### Preprocessing

- Duplicate removal
- Standard scaling
- One-hot encoding

### Test Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 4041.92 | 6162.78 | 0.777 |
| KNN | 3849.99 | 6879.84 | 0.723 |

Linear Regression achieved the lowest RMSE and highest R² score.

## Part B - Image Classification

Classify animal images using the Animals-10 dataset.

### Selected Classes

- Horse
- Elephant
- Butterfly

The balanced dataset contains 4,200 images.

### Preprocessing and Feature Extraction

- Image resizing (128 × 128)
- Pixel normalization
- Training data augmentation
- HOG, HSV, and LBP feature extraction
- StandardScaler and PCA

The combined feature vector contains 2,436 features.

### Test Results

| Model | Accuracy |
|---|---:|
| Logistic Regression | 85.40% |
| KNN | 83.81% |
| K-Means | 65.71% |
| Ensemble (Bonus) | 88.10% |

### Bonus - Ensemble Learning

A soft-voting ensemble combines Logistic Regression and KNN using equal weights.

The ensemble achieved the highest test accuracy of 88.10%.

## Part C - Text Classification

Classify SMS messages as Spam or Ham using the SMS Spam Collection dataset.

### Preprocessing and Feature Extraction

- Text cleaning and normalization
- Stopword removal
- Label encoding
- TF-IDF vectorization

### Test Results

| Model | Accuracy | Spam F1-score |
|---|---:|---:|
| Logistic Regression | 97.50% | 89.62% |
| Linear SVM | 97.37% | 88.89% |

Logistic Regression achieved the highest accuracy and spam F1-score.

## Graphical User Interface

The Streamlit GUI integrates all three tasks:

- Numerical: Predict medical insurance charges.
- Image: Upload and classify animal images.
- Text: Detect spam messages.

The application loads saved models without retraining.

## Project Structure

```text
ML_Project/
├── numerical/
├── image/
├── text/
├── models/
├── gui/
│   └── main.py
├── requirements.txt
├── Report.docx
└── README.md
```

## Dataset Sources

- Medical Insurance Dataset:https://www.kaggle.com/datasets/rahulvyasm/medical-insurance-cost-prediction?resource=download
- Animals-10 Dataset:https://www.kaggle.com/datasets/alessiocorrado99/animals10
- SMS Spam Collection Dataset: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset

## Installation

Clone the repository:

```bash
git clone https://github.com/vJalalv/ML_Project.git
cd ML_Project
```

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

Download NLTK stopwords:

```bash
python -m nltk.downloader stopwords
```

## Running the Notebooks

1. Download the datasets.
2. Place them in the required directories.
3. Open the notebooks using VS Code or Jupyter Notebook.
4. Run the cells in order.

## Running the GUI

From the project root directory, run:

```bash
python -m streamlit run gui/main.py
```

For Windows with Python 3.13:

```bash
py -3.13 -m streamlit run gui/main.py
```

Open the application at:

http://localhost:8501

## Technologies Used

Python, NumPy, Pandas, Scikit-learn, OpenCV, Scikit-image, Matplotlib, NLTK, Joblib, and Streamlit.

## Project Report

Detailed methodology, model evaluation, GUI screenshots, and team contributions are included in `Report.docx`.
