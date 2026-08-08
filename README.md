# CardioGuard AI

## Explainable Cardiovascular Risk Prediction & Clinical AI Assistant

CardioGuard  is an end-to-end machine learning web application built for **cardiovascular risk classification**, multi-model evaluation, feature-level explainability, hypothetical what-if risk simulation, and interactive clinical review support powered by an AI assistant.

## ⚠️ Important Medical Disclaimer
 This project is an educational and research prototype developed for machine learning model demonstration, risk screening evaluation, and decision-support exploration. It is **NOT** a medical diagnostic system and must **NOT** be used as a substitute for professional medical judgment. 


## 1. Problem Statement & Objective

Cardiovascular diseases (CVDs) remain a leading global cause of mortality. Early risk screening assists clinicians in prioritizing patients for secondary diagnostic evaluation.

### Project Objectives:
1. **Classify Risk**: Train interpretable and ensemble ML models on cardiovascular physiological features.
2. **Compare Models**: Evaluate Logistic Regression, Decision Trees, and Random Forests using standardized metrics (Accuracy, Precision, Recall, F1, ROC-AUC).
3. **Select Optimal Screening Model**: Prioritize **Recall (Sensitivity)** to minimize False Negatives (missed high-risk patients).
4. **Provide Explainability**: Display model feature importances to show which factors strongly influenced the prediction.
5. **Simulate Scenarios**: Enable a What-If simulator to inspect hypothetical probability shifts under modified numerical parameters.
6. **Support Clinical Review**: Offer an AI Assistant that answers questions about the current patient assessment without database overhead.


## 2. Dataset & Features

The application uses the benchmark **UCI Cleveland Heart Disease Dataset** (303 patient records, 14 attributes).

### Input Features (13 Attributes):
- `age`: Patient age in years.
- `sex`: Biological sex (0 = Female, 1 = Male).
- `cp`: Chest pain type (0 = Typical Angina, 1 = Atypical Angina, 2 = Non-anginal Pain, 3 = Asymptomatic).
- `trestbps`: Resting blood pressure in mm Hg upon hospital admission.
- `chol`: Serum cholesterol level in mg/dl.
- `fbs`: Fasting blood sugar > 120 mg/dl (0 = False, 1 = True).
- `restecg`: Resting electrocardiographic results (0 = Normal, 1 = ST-T Abnormality, 2 = LV Hypertrophy).
- `thalach`: Maximum heart rate achieved during stress testing (bpm).
- `exang`: Exercise-induced angina (0 = No, 1 = Yes).
- `oldpeak`: ST depression induced by exercise relative to rest (mm).
- `slope`: Slope of peak exercise ST segment (0 = Upsloping, 1 = Flat, 2 = Downsloping).
- `ca`: Number of major blood vessels (0–4) colored by fluoroscopy.
- `thal`: Thalassemia stress test result (1 = Normal, 2 = Fixed Defect, 3 = Reversible Defect).

### Target Variable:
- `target`: Cardiovascular Risk Classification (0 = Lower/Normal Risk, 1 = Higher Risk).

## 3. Preprocessing & Data Leakage Prevention

- **Split Strategy**: Stratified Train/Test split (80% training, 20% testing).
- **ColumnTransformer Pipeline**:
  - `StandardScaler` applied to numerical features (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`).
  - `OneHotEncoder` applied to categorical variables (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`).
- **Leakage Control**: Preprocessing parameters (means, standard deviations, categorical encodings) are fit **only** on the training set and applied to test and runtime inputs.

## 4. Machine Learning Models

### A. Logistic Regression (Baseline)
Interpretable linear model mapping feature combinations to risk probabilities.
$$\text{Linear score } z = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_n x_n$$
$$\text{Predicted Probability } P(y=1) = \frac{1}{1 + e^{-z}}$$

### B. Decision Tree Classifier
Hierarchical decision rules partitioning feature space based on split purity criteria:
$$\text{Gini Impurity} = 1 - \sum_{i=1}^C p_i^2$$
$$\text{Entropy} = -\sum_{i=1}^C p_i \log_2(p_i)$$

### C. Random Forest Classifier
Ensemble of decision trees ($B=100$) constructed with bootstrap aggregation (bagging) and feature subspace sampling to optimize generalization performance:
$$\hat{P}(y=1) = \frac{1}{B} \sum_{b=1}^B P_b(y=1 \vert \mathbf{x})$$

## 5. Model Evaluation & Selection

Models are evaluated on the test set across six metrics:
1. **Accuracy**
2. **Precision**
3. **Recall (Sensitivity)** — *Crucial in screening to minimize False Negatives*
4. **F1-Score**
5. **ROC-AUC**
6. **Confusion Matrix**

The optimal model is dynamically selected based on a weighted evaluation prioritizing Recall and F1-Score:

Selected model: Random Forest / Decision Tree / Logistic Regression
Reason: Achieved highest composite performance prioritizing Recall (Sensitivity) to minimize missed high-risk cases.

## 6. Architecture & System Flow

```mermaid
flowchart TD
    A[Patient Assessment Input] --> B[preprocessing.py Transformer]
    B --> C[prediction.py Multi-Model Engine]
    C --> D1[Logistic Regression]
    C --> D2[Decision Tree]
    C --> D3[Random Forest]
    D1 --> E[Result Card & Model Comparison]
    D2 --> E
    D3 --> E
    E --> F[explainability.py Feature Importances]
    E --> G[What-If Risk Simulator]
    E & F & G --> H[ai_assistant.py Clinical Review Assistant]

## 7. Installation & Setup

### Requirements
- Python 3.10+
- `pip`

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Configure Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Add your API key (optional for LLM functionality):
```env
GEMINI_API_KEY=your_gemini_api_key_here
# or
OPENAI_API_KEY=your_openai_api_key_here

*(Note: If no API key is provided, CardioGuard AI seamlessly operates in local clinical decision-support response mode).*

## 8. Running the Application

### Step 1: Train Models
Run model training script to process data, fit models, evaluate metrics, and save serialized `.pkl` artifacts:
```s
python train_models.py
```

### Step 2: Launch Streamlit App

streamlit run app.py

## 10. NOTE:
- **Dataset Size**: Trained on the 303-patient UCI Cleveland dataset. Further validation on larger diverse cohorts is required for real-world deployment.
- **Simulation**: What-If simulation demonstrates algorithmic sensitivity, not direct patient intervention outcomes.