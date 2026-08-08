import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

# Feature Definitions
NUMERICAL_FEATURES = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
CATEGORICAL_FEATURES = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
ALL_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = 'target'

# UI Metadata & Human-Readable Labels
FEATURE_METADATA = {
    'age': {
        'label': 'Age (years)',
        'tooltip': 'Patient age in completed years.',
        'min': 18, 'max': 100, 'default': 55
    },
    'sex': {
        'label': 'Biological Sex',
        'tooltip': 'Biological sex assigned at birth.',
        'options': {0: 'Female', 1: 'Male'},
        'default': 1
    },
    'cp': {
        'label': 'Chest Pain Type',
        'tooltip': 'Type of chest pain experienced.',
        'options': {
            0: 'Typical Angina',
            1: 'Atypical Angina',
            2: 'Non-anginal Pain',
            3: 'Asymptomatic'
        },
        'default': 0
    },
    'trestbps': {
        'label': 'Resting Blood Pressure (mm Hg)',
        'tooltip': 'Resting blood pressure measured upon hospital admission.',
        'min': 80, 'max': 220, 'default': 130
    },
    'chol': {
        'label': 'Serum Cholesterol (mg/dl)',
        'tooltip': 'Serum cholesterol level measured in mg/dl.',
        'min': 100, 'max': 600, 'default': 240
    },
    'fbs': {
        'label': 'Fasting Blood Sugar > 120 mg/dl',
        'tooltip': 'Fasting blood sugar status (> 120 mg/dl indicates elevated risk).',
        'options': {0: 'False (<= 120 mg/dl)', 1: 'True (> 120 mg/dl)'},
        'default': 0
    },
    'restecg': {
        'label': 'Resting ECG Results',
        'tooltip': 'Resting electrocardiographic measurement results.',
        'options': {
            0: 'Normal',
            1: 'ST-T Wave Abnormality (T wave inversions and/or ST elevation/depression)',
            2: 'Left Ventricular Hypertrophy (Est. by Estes criteria)'
        },
        'default': 0
    },
    'thalach': {
        'label': 'Maximum Heart Rate Achieved (bpm)',
        'tooltip': 'Maximum heart rate achieved during exercise stress testing.',
        'min': 60, 'max': 220, 'default': 150
    },
    'exang': {
        'label': 'Exercise-Induced Angina',
        'tooltip': 'Chest pain induced by exercise stress.',
        'options': {0: 'No', 1: 'Yes'},
        'default': 0
    },
    'oldpeak': {
        'label': 'ST Depression (Oldpeak)',
        'tooltip': 'ST depression induced by exercise relative to rest (in mm).',
        'min': 0.0, 'max': 10.0, 'default': 1.0, 'step': 0.1
    },
    'slope': {
        'label': 'Slope of Peak Exercise ST Segment',
        'tooltip': 'The slope of the peak exercise ST segment on ECG.',
        'options': {
            0: 'Upsloping (Normal)',
            1: 'Flat',
            2: 'Downsloping (Abnormal)'
        },
        'default': 1
    },
    'ca': {
        'label': 'Major Vessels Colored by Fluoroscopy (0-4)',
        'tooltip': 'Number of major blood vessels (0-4) colored by fluoroscopy.',
        'options': {0: '0 Vessels', 1: '1 Vessel', 2: '2 Vessels', 3: '3 Vessels', 4: '4 Vessels'},
        'default': 0
    },
    'thal': {
        'label': 'Thalassemia Result',
        'tooltip': 'Nuclear medicine thallium stress test result.',
        'options': {
            1: 'Normal',
            2: 'Fixed Defect (No blood flow in tissue)',
            3: 'Reversible Defect (Partial blood flow blockage)'
        },
        'default': 2
    }
}

def build_preprocessor():
    """
    Builds a ColumnTransformer to scale numerical features and passthrough or one-hot encode categorical features.
    StandardScaler is used for numerical features to optimize Logistic Regression convergence.
    """
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), NUMERICAL_FEATURES),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL_FEATURES)
        ],
        remainder='drop'
    )
    return preprocessor

def prepare_input_dataframe(input_dict):
    """
    Converts a single patient input dictionary into a pandas DataFrame matching exact training feature order.
    """
    df = pd.DataFrame([input_dict])
    # Ensure correct column ordering
    return df[ALL_FEATURES]
