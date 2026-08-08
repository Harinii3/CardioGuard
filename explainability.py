import numpy as np
import pandas as pd
from preprocessing import NUMERICAL_FEATURES, CATEGORICAL_FEATURES, ALL_FEATURES, FEATURE_METADATA

def get_feature_importance_explanation(predictor_obj, model_name="Random Forest"):
    """
    Computes aggregated feature importances for original 13 patient input features.
    Maps transformed one-hot columns back to parent features for clean clinician viewing.
    """
    if not predictor_obj.is_loaded:
        return None

    model = predictor_obj.models.get(model_name)
    preprocessor = predictor_obj.preprocessor

    if model is None or preprocessor is None:
        return None

    # Get feature names from transformer
    try:
        cat_encoder = preprocessor.named_transformers_['cat']
        cat_feature_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES))
    except Exception:
        cat_feature_names = CATEGORICAL_FEATURES

    transformed_feature_names = NUMERICAL_FEATURES + cat_feature_names

    # Extract raw feature importances or coefficients
    if hasattr(model, "feature_importances_"):
        raw_importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        raw_importances = np.abs(model.coef_[0])
    else:
        raw_importances = np.ones(len(transformed_feature_names)) / len(transformed_feature_names)

    # Aggregate one-hot feature importances back to original 13 input features
    aggregated_importances = {feat: 0.0 for feat in ALL_FEATURES}

    for idx, feature_name in enumerate(transformed_feature_names):
        weight = float(raw_importances[idx])
        # Find which parent feature this transformed column belongs to
        parent_feature = None
        for original_feat in ALL_FEATURES:
            if feature_name == original_feat or feature_name.startswith(f"{original_feat}_"):
                parent_feature = original_feat
                break
        if parent_feature:
            aggregated_importances[parent_feature] += weight
        else:
            # Fallback
            for orig in ALL_FEATURES:
                if orig in feature_name:
                    aggregated_importances[orig] += weight
                    break

    # Normalize aggregated importances to sum to 100%
    total_weight = sum(aggregated_importances.values())
    if total_weight > 0:
        aggregated_importances = {k: v / total_weight for k, v in aggregated_importances.items()}

    # Create sorted DataFrame
    df_imp = pd.DataFrame([
        {
            'feature': feat,
            'feature_label': FEATURE_METADATA.get(feat, {}).get('label', feat),
            'importance': importance,
            'importance_percent': f"{round(importance * 100, 1)}%"
        }
        for feat, importance in aggregated_importances.items()
    ]).sort_values(by='importance', ascending=False).reset_index(drop=True)

    return df_imp
