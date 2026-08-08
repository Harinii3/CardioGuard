import os
import joblib
import pandas as pd
import numpy as np
from preprocessing import prepare_input_dataframe, FEATURE_METADATA

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")

class PredictionEngine:
    def __init__(self):
        self.preprocessor = None
        self.models = {}
        self.evaluation_meta = None
        self.is_loaded = False
        self.load_models()

    def load_models(self):
        """Loads serialized preprocessor, trained models, and evaluation metadata."""
        try:
            preprocessor_path = os.path.join(MODELS_DIR, "preprocessor.pkl")
            eval_path = os.path.join(MODELS_DIR, "evaluation_results.pkl")
            lr_path = os.path.join(MODELS_DIR, "logistic_regression.pkl")
            dt_path = os.path.join(MODELS_DIR, "decision_tree.pkl")
            rf_path = os.path.join(MODELS_DIR, "random_forest.pkl")

            if not os.path.exists(eval_path) or not os.path.exists(preprocessor_path):
                self.is_loaded = False
                return False

            self.preprocessor = joblib.load(preprocessor_path)
            self.evaluation_meta = joblib.load(eval_path)
            self.models['Logistic Regression'] = joblib.load(lr_path)
            self.models['Decision Tree'] = joblib.load(dt_path)
            self.models['Random Forest'] = joblib.load(rf_path)
            self.is_loaded = True
            return True
        except Exception as e:
            print(f"Error loading models: {e}")
            self.is_loaded = False
            return False

    def predict_single(self, input_dict):
        """
        Runs predictions across all 3 trained models for a single patient assessment.
        Returns detailed prediction payload.
        """
        if not self.is_loaded:
            if not self.load_models():
                raise RuntimeError("Models are not trained. Please run 'python train_models.py' first.")

        df_input = prepare_input_dataframe(input_dict)
        X_trans = self.preprocessor.transform(df_input)

        results = {}
        for name, model in self.models.items():
            pred = int(model.predict(X_trans)[0])
            proba = float(model.predict_proba(X_trans)[0][1]) if hasattr(model, "predict_proba") else 0.0
            results[name] = {
                'prediction_code': pred,
                'prediction_label': 'Higher Risk' if pred == 1 else 'Lower/Normal Risk',
                'probability': proba,
                'probability_percent': f"{round(proba * 100, 1)}%"
            }

        selected_model_name = self.evaluation_meta.get('selected_model', 'Random Forest')
        selected_result = results[selected_model_name]

        return {
            'selected_model': selected_model_name,
            'selection_reason': self.evaluation_meta.get('selection_reason', ''),
            'selected_prediction': selected_result['prediction_label'],
            'selected_probability': selected_result['probability'],
            'selected_probability_percent': selected_result['probability_percent'],
            'all_models': results,
            'evaluation_metrics': self.evaluation_meta.get('evaluation', {}),
            'input_data': input_dict
        }

# Global Singleton Instance
predictor = PredictionEngine()
