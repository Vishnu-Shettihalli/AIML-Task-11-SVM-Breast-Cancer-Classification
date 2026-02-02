# SVM – Breast Cancer Classification

## 📌 Overview
This project focuses on building and evaluating Support Vector Machine (SVM) models for breast cancer classification using the **Scikit-learn Breast Cancer Dataset**.  
The objective is to understand kernel-based classification, the importance of feature scaling, and hyperparameter tuning for improving model performance in a medical classification problem.

---

## 📂 Dataset
- Source: `sklearn.datasets.load_breast_cancer`
- Classes:
  - `0` → Malignant
  - `1` → Benign
- The dataset contains numerical features describing cell nuclei characteristics extracted from breast mass images.

---

## 🛠 Tools & Libraries Used
- Python
- Scikit-learn
- Pandas, NumPy
- Matplotlib, Seaborn
- Joblib

---

## 🧠 Project Workflow

### 1. Data Loading & Exploration
- Loaded the dataset using `load_breast_cancer()`
- Inspected feature names, data shape, and target distribution
- Visualized class balance to understand dataset structure

### 2. Feature Scaling
- Applied **StandardScaler**
- Scaling was required because SVM relies on distance-based margin optimization

### 3. Train–Test Split
- Split data into 80% training and 20% testing
- Used stratification to preserve class distribution
- Set a fixed random state for reproducibility

### 4. Baseline Model – Linear SVM
- Built a baseline SVM with a linear kernel
- Used a pipeline to combine scaling and model training
- Evaluated performance using accuracy and classification report

### 5. Non-Linear Model – RBF SVM
- Trained SVM with RBF kernel to capture non-linear patterns
- Observed improved performance compared to the linear kernel

### 6. Hyperparameter Tuning
- Used **GridSearchCV** to tune `C` and `gamma`
- Performed 5-fold cross-validation
- Selected the best-performing model based on accuracy

### 7. Model Evaluation
- Evaluated the tuned model using:
  - Confusion Matrix
  - Classification Report
- Paid special attention to false negatives due to medical context

### 8. ROC Curve & AUC
- Plotted ROC curve
- Calculated AUC score to measure overall class separability

### 9. Model Saving
- Saved the final tuned pipeline (scaler + SVM) using `joblib`
- Verified successful reloading and inference

---

## 📊 Results
- RBF SVM outperformed the linear SVM
- Hyperparameter tuning further improved generalization
- High AUC score indicates strong classification capability

---

## 📁 Project Structure
```
AIML TASK-11/
│
├── notebook/
│ └── svm_breast_cancer.ipynb
│
├── models/
│ └── svm_best_model.pkl
│
├── outputs/
│ ├── confusion_matrix.png
│ └── roc_curve.png
│
├── README.md
└── Report.txt
```

---

## ✅ Conclusion
This task helped me understand how SVMs work in real-world medical classification problems, the importance of feature scaling, kernel selection, and systematic hyperparameter tuning. The project also emphasized the need for proper evaluation metrics beyond accuracy.
