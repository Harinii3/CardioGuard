import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dotenv import load_dotenv

from preprocessing import FEATURE_METADATA, ALL_FEATURES
from prediction import predictor
from explainability import get_feature_importance_explanation
from ai_assistant import generate_ai_response

load_dotenv()

# Page Configuration
st.set_page_config(
    page_title="CardioGuard AI — Clinical Risk Assistant",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Healthcare Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        color: #1e3a8a;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #475569;
        margin-bottom: 1.5rem;
    }
    .disclaimer-box {
        background-color: #fef2f2;
        border-left: 4px solid #ef4444;
        padding: 1rem;
        border-radius: 6px;
        color: #991b1b;
        font-size: 0.9rem;
        margin-bottom: 1.5rem;
    }
    .result-card-high {
        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
        border: 1px solid #fca5a5;
        border-radius: 10px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }
    .result-card-low {
        background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
        border: 1px solid #86efac;
        border-radius: 10px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: 800;
    }
    .metric-label {
        font-size: 0.9rem;
        text-transform: uppercase;
        color: #64748b;
        letter-spacing: 0.05em;
    }
    .badge-selected {
        background-color: #2563eb;
        color: white;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if 'current_assessment' not in st.session_state:
    st.session_state.current_assessment = None
if 'feature_importance_df' not in st.session_state:
    st.session_state.feature_importance_df = None
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'what_if_data' not in st.session_state:
    st.session_state.what_if_data = None

# Sidebar — Model Pipeline Status & Info
with st.sidebar:
    st.image("https://img.icons8.com/color/96/heart-health.png", width=64)
    st.title("CardioGuard AI")
    st.caption("Explainable Risk Screening & Decision Support")
    
    st.divider()
    
    if predictor.is_loaded:
        st.success("✅ Models Loaded")
        meta = predictor.evaluation_meta
        st.write(f"**Selected Model:** {meta.get('selected_model')}")
        st.write(f"**Dataset:** UCI Cleveland (303 rows)")
    else:
        st.error("⚠️ Models not trained")
        st.info("Run `python train_models.py` in your terminal to train models.")
        if st.button("Train Models Now"):
            with st.spinner("Training ML models..."):
                from train_models import train_and_evaluate
                train_and_evaluate()
                predictor.load_models()
                st.rerun()

    st.divider()
    st.markdown("### 📚 Model Summary")
    st.markdown("""
    - **Logistic Regression**: Interpretable linear baseline with sigmoid probability mapping.
    - **Decision Tree**: Rule-based hierarchical splitting (Gini/Entropy).
    - **Random Forest**: Ensemble of decision trees optimizing generalization.
    """)

# Main Title & Medical Disclaimer
st.markdown('<div class="main-header">CardioGuard AI</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Explainable Cardiovascular Risk Prediction & Clinical AI Assistant</div>', unsafe_allow_html=True)

st.markdown("""
<div class="disclaimer-box">
    <strong>MEDICAL DISCLAIMER:</strong> This project is an educational/research prototype for cardiovascular risk screening 
    and model-assisted clinical review. It is NOT a medical diagnostic system and should not be used as a substitute for 
    professional medical judgment. Model probabilities are predictions from the trained dataset and do not represent guaranteed clinical outcomes.
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# SECTION 1 — PATIENT ASSESSMENT FORM
# ---------------------------------------------------------
st.header("1. Patient Assessment Input")
st.caption("Enter patient physiological parameters below to run multi-model cardiovascular risk prediction.")

with st.form("assessment_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Demographics & Vitals")
        age = st.number_input(
            FEATURE_METADATA['age']['label'],
            min_value=FEATURE_METADATA['age']['min'],
            max_value=FEATURE_METADATA['age']['max'],
            value=FEATURE_METADATA['age']['default'],
            help=FEATURE_METADATA['age']['tooltip']
        )
        sex = st.selectbox(
            FEATURE_METADATA['sex']['label'],
            options=list(FEATURE_METADATA['sex']['options'].keys()),
            format_func=lambda x: FEATURE_METADATA['sex']['options'][x],
            index=1,
            help=FEATURE_METADATA['sex']['tooltip']
        )
        trestbps = st.number_input(
            FEATURE_METADATA['trestbps']['label'],
            min_value=FEATURE_METADATA['trestbps']['min'],
            max_value=FEATURE_METADATA['trestbps']['max'],
            value=FEATURE_METADATA['trestbps']['default'],
            help=FEATURE_METADATA['trestbps']['tooltip']
        )
        chol = st.number_input(
            FEATURE_METADATA['chol']['label'],
            min_value=FEATURE_METADATA['chol']['min'],
            max_value=FEATURE_METADATA['chol']['max'],
            value=FEATURE_METADATA['chol']['default'],
            help=FEATURE_METADATA['chol']['tooltip']
        )

    with col2:
        st.subheader("Symptoms & ECG")
        cp = st.selectbox(
            FEATURE_METADATA['cp']['label'],
            options=list(FEATURE_METADATA['cp']['options'].keys()),
            format_func=lambda x: FEATURE_METADATA['cp']['options'][x],
            index=FEATURE_METADATA['cp']['default'],
            help=FEATURE_METADATA['cp']['tooltip']
        )
        fbs = st.selectbox(
            FEATURE_METADATA['fbs']['label'],
            options=list(FEATURE_METADATA['fbs']['options'].keys()),
            format_func=lambda x: FEATURE_METADATA['fbs']['options'][x],
            index=FEATURE_METADATA['fbs']['default'],
            help=FEATURE_METADATA['fbs']['tooltip']
        )
        restecg = st.selectbox(
            FEATURE_METADATA['restecg']['label'],
            options=list(FEATURE_METADATA['restecg']['options'].keys()),
            format_func=lambda x: FEATURE_METADATA['restecg']['options'][x],
            index=FEATURE_METADATA['restecg']['default'],
            help=FEATURE_METADATA['restecg']['tooltip']
        )
        thalach = st.number_input(
            FEATURE_METADATA['thalach']['label'],
            min_value=FEATURE_METADATA['thalach']['min'],
            max_value=FEATURE_METADATA['thalach']['max'],
            value=FEATURE_METADATA['thalach']['default'],
            help=FEATURE_METADATA['thalach']['tooltip']
        )

    with col3:
        st.subheader("Stress Test & Cardiac Imaging")
        exang = st.selectbox(
            FEATURE_METADATA['exang']['label'],
            options=list(FEATURE_METADATA['exang']['options'].keys()),
            format_func=lambda x: FEATURE_METADATA['exang']['options'][x],
            index=FEATURE_METADATA['exang']['default'],
            help=FEATURE_METADATA['exang']['tooltip']
        )
        oldpeak = st.number_input(
            FEATURE_METADATA['oldpeak']['label'],
            min_value=FEATURE_METADATA['oldpeak']['min'],
            max_value=FEATURE_METADATA['oldpeak']['max'],
            value=FEATURE_METADATA['oldpeak']['default'],
            step=FEATURE_METADATA['oldpeak']['step'],
            help=FEATURE_METADATA['oldpeak']['tooltip']
        )
        slope = st.selectbox(
            FEATURE_METADATA['slope']['label'],
            options=list(FEATURE_METADATA['slope']['options'].keys()),
            format_func=lambda x: FEATURE_METADATA['slope']['options'][x],
            index=FEATURE_METADATA['slope']['default'],
            help=FEATURE_METADATA['slope']['tooltip']
        )
        ca = st.selectbox(
            FEATURE_METADATA['ca']['label'],
            options=list(FEATURE_METADATA['ca']['options'].keys()),
            format_func=lambda x: FEATURE_METADATA['ca']['options'][x],
            index=FEATURE_METADATA['ca']['default'],
            help=FEATURE_METADATA['ca']['tooltip']
        )
        thal = st.selectbox(
            FEATURE_METADATA['thal']['label'],
            options=list(FEATURE_METADATA['thal']['options'].keys()),
            format_func=lambda x: FEATURE_METADATA['thal']['options'][x],
            index=1,
            help=FEATURE_METADATA['thal']['tooltip']
        )

    submit_button = st.form_submit_button(
        "⚡ Analyze Cardiovascular Risk",
        type="primary",
        use_container_width=True
    )

if submit_button:
    if not predictor.is_loaded:
        st.error("Error: Models are not trained yet. Please click 'Train Models Now' in the sidebar or run python train_models.py.")
    else:
        input_data = {
            'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps, 'chol': chol,
            'fbs': fbs, 'restecg': restecg, 'thalach': thalach, 'exang': exang,
            'oldpeak': oldpeak, 'slope': slope, 'ca': ca, 'thal': thal
        }
        assessment = predictor.predict_single(input_data)
        st.session_state.current_assessment = assessment
        st.session_state.feature_importance_df = get_feature_importance_explanation(predictor, assessment['selected_model'])
        st.session_state.what_if_data = None
        st.rerun()

# ---------------------------------------------------------
# SECTION 2 & 3 & 4 — RESULTS, COMPARISON & EXPLAINABILITY
# ---------------------------------------------------------
if st.session_state.current_assessment:
    assessment = st.session_state.current_assessment
    st.divider()

    # Section 2: Result Section
    st.header("2. Cardiovascular Risk Assessment Result")
    is_high_risk = assessment['selected_prediction'] == "Higher Risk"
    card_class = "result-card-high" if is_high_risk else "result-card-low"
    badge_color = "#dc2626" if is_high_risk else "#16a34a"

    res_col1, res_col2, res_col3 = st.columns([1.5, 1, 1])

    with res_col1:
        st.markdown(f"""
        <div class="{card_class}">
            <div style="color: {badge_color}; font-weight: 700; font-size: 1.1rem;">
                PREDICTION: {assessment['selected_prediction'].upper()}
            </div>
            <div style="font-size: 2.4rem; font-weight: 800; margin: 0.5rem 0; color: #1e293b;">
                {assessment['selected_probability_percent']}
            </div>
            <div style="font-size: 0.95rem; color: #475569;">
                predicted probability according to the trained model.
            </div>
            <div style="margin-top: 1rem;">
                <span class="badge-selected">Selected Model: {assessment['selected_model']}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with res_col2:
        st.metric("Primary Model", assessment['selected_model'])
        st.metric("Risk Level", assessment['selected_prediction'])

    with res_col3:
        st.metric("Model Probability Score", assessment['selected_probability_percent'])
        st.caption("Statistical prediction based on UCI Cleveland training dataset.")

    st.markdown("""
    *Note: Wording explicitly reflects statistical model output ("82% predicted probability according to the trained model"). 
    This prediction does NOT claim medical certainty or diagnose a heart attack.*
    """)

    st.divider()

    # Section 3: Model Comparison
    st.header("3. Multi-Model Comparison & Evaluation")
    st.caption("Comparison of predictions across interpretable and ensemble classification models.")

    comp_col1, comp_col2 = st.columns([1, 1])

    with comp_col1:
        st.subheader("Model Predictions")
        table_rows = []
        for m_name, m_val in assessment['all_models'].items():
            is_selected = "⭐ (Selected)" if m_name == assessment['selected_model'] else ""
            table_rows.append({
                "Model": f"{m_name} {is_selected}",
                "Prediction": m_val['prediction_label'],
                "Probability Score": m_val['probability_percent']
            })
        st.table(pd.DataFrame(table_rows))

        st.info(f"**Selected Model Rationale:** {assessment['selection_reason']}")

    with comp_col2:
        st.subheader("Probability Score Comparison")
        m_names = list(assessment['all_models'].keys())
        m_probas = [assessment['all_models'][m]['probability'] * 100 for m in m_names]

        fig_comp = px.bar(
            x=m_names,
            y=m_probas,
            labels={'x': 'Model', 'y': 'Predicted Risk Probability (%)'},
            color=m_probas,
            color_continuous_scale=['#86efac', '#fca5a5', '#dc2626'],
            range_y=[0, 100],
            text=[f"{p:.1f}%" for p in m_probas]
        )
        fig_comp.update_layout(showlegend=False, height=280, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_comp, use_container_width=True)

    with st.expander("📖 Mathematical & Model Formulation Details"):
        st.markdown(r"""
        #### A. Logistic Regression Baseline
        Model linear score equation:
        $$z = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \dots + \beta_n x_n$$
        Sigmoid probability transformation:
        $$P(y=1) = \frac{1}{1 + e^{-z}}$$

        #### B. Decision Tree Classifier
        Learns feature decision boundaries optimizing split purity using **Gini Impurity** or **Entropy**:
        $$\text{Gini} = 1 - \sum_{i=1}^C p_i^2 \quad \vert \quad \text{Entropy} = -\sum_{i=1}^C p_i \log_2(p_i)$$

        #### C. Random Forest Classifier
        Aggregates predictions from an ensemble of $B$ decision trees to reduce prediction variance:
        $$\hat{P}(y=1) = \frac{1}{B} \sum_{b=1}^B P_b(y=1 \vert \mathbf{x})$$
        """)

    st.divider()

    # Section 4: Explainable AI
    st.header("4. Explainable AI — Why did the model make this prediction?")
    st.markdown("*These features had a strong influence on the model's prediction in this assessment.*")

    if st.session_state.feature_importance_df is not None:
        df_imp = st.session_state.feature_importance_df.head(7)

        exp_col1, exp_col2 = st.columns([1.2, 1])

        with exp_col1:
            fig_imp = px.bar(
                df_imp,
                x='importance',
                y='feature_label',
                orientation='h',
                labels={'importance': 'Relative Feature Importance Weight', 'feature_label': 'Risk Factor Feature'},
                color='importance',
                color_continuous_scale='Blues'
            )
            fig_imp.update_layout(yaxis={'categoryorder': 'total ascending'}, height=320, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_imp, use_container_width=True)

        with exp_col2:
            st.subheader("Top Influential Features")
            for idx, row in df_imp.head(5).iterrows():
                st.markdown(f"**{idx+1}. {row['feature_label']}** — *Weight: {row['importance_percent']}*")
            st.caption("Note: Feature importance indicates statistical influence within the model, not physiological causation.")

    st.divider()

    # ---------------------------------------------------------
    # SECTION 5 — WHAT-IF RISK SIMULATOR
    # ---------------------------------------------------------
    st.header("5. What-If Risk Simulation")
    st.caption("Modify key numerical risk parameters temporarily to observe hypothetical model probability changes.")

    with st.expander("⚡ Open What-If Simulator", expanded=False):
        st.markdown("**Hypothetical Model Simulation Controls**")
        sim_col1, sim_col2, sim_col3, sim_col4 = st.columns(4)

        orig_inp = assessment['input_data']

        with sim_col1:
            sim_bps = st.number_input("Hypothetical BP (mm Hg)", 80, 220, int(orig_inp['trestbps']), key="sim_bps")
        with sim_col2:
            sim_chol = st.number_input("Hypothetical Cholesterol (mg/dl)", 100, 600, int(orig_inp['chol']), key="sim_chol")
        with sim_col3:
            sim_thalach = st.number_input("Hypothetical Max HR (bpm)", 60, 220, int(orig_inp['thalach']), key="sim_thalach")
        with sim_col4:
            sim_oldpeak = st.number_input("Hypothetical ST Dep. (mm)", 0.0, 10.0, float(orig_inp['oldpeak']), step=0.1, key="sim_oldpeak")

        if st.button("Run What-If Simulation", type="secondary"):
            hypo_dict = orig_inp.copy()
            hypo_dict['trestbps'] = sim_bps
            hypo_dict['chol'] = sim_chol
            hypo_dict['thalach'] = sim_thalach
            hypo_dict['oldpeak'] = sim_oldpeak

            hypo_assessment = predictor.predict_single(hypo_dict)

            st.session_state.what_if_data = {
                'original_probability': assessment['selected_probability'],
                'original_probability_percent': assessment['selected_probability_percent'],
                'hypothetical_probability': hypo_assessment['selected_probability'],
                'hypothetical_probability_percent': hypo_assessment['selected_probability_percent'],
                'hypothetical_prediction': hypo_assessment['selected_prediction'],
                'modified_params': f"BP: {sim_bps}, Chol: {sim_chol}, Max HR: {sim_thalach}, ST Dep: {sim_oldpeak}"
            }
            st.rerun()

    if st.session_state.what_if_data:
        w_data = st.session_state.what_if_data
        st.info(f"**Hypothetical Model Simulation Result:**")
        w_col1, w_col2, w_col3 = st.columns(3)
        w_col1.metric("Original Model Probability", w_data['original_probability_percent'])
        w_col2.metric("Hypothetical Model Probability", w_data['hypothetical_probability_percent'])
        
        diff = w_data['hypothetical_probability'] - w_data['original_probability']
        diff_str = f"{diff*100:+.1f}% shift"
        w_col3.metric("Hypothetical Probability Shift", diff_str)

        st.markdown(
            f"*The trained model's predicted probability changed from {w_data['original_probability_percent']} to "
            f"{w_data['hypothetical_probability_percent']} under the hypothetical input values. "
            f"This simulation demonstrates algorithmic behavior and does NOT guarantee equivalent clinical risk change in a patient.*"
        )

    st.divider()

    # ---------------------------------------------------------
    # SECTION 6 — AI CLINICAL REVIEW ASSISTANT
    # ---------------------------------------------------------
    st.header("6. CardioGuard AI Clinical Review Assistant")
    st.caption("Ask questions about the current model assessment, feature importances, and what-if simulations.")

    # Suggested Prompts
    st.markdown("##### 💡 Suggested Questions")
    sug_col1, sug_col2, sug_col3 = st.columns(3)
    
    selected_prompt = None
    with sug_col1:
        if st.button("Why is the risk higher?", use_container_width=True):
            selected_prompt = "Why did the model classify this patient as higher risk?"
        if st.button("Summarize this assessment", use_container_width=True):
            selected_prompt = "Summarize the current assessment for a clinician."
    with sug_col2:
        if st.button("Explain important risk factors", use_container_width=True):
            selected_prompt = "Which features influenced the prediction most?"
        if st.button("What lifestyle factors to discuss?", use_container_width=True):
            selected_prompt = "What lifestyle factors could a clinician discuss with this patient?"
    with sug_col3:
        if st.button("What to review in follow-up?", use_container_width=True):
            selected_prompt = "What should be considered during follow-up?"
        if st.session_state.what_if_data and st.button("Explain What-If change", use_container_width=True):
            selected_prompt = "Why did the model probability change in the What-If simulation?"

    # Chat Messages Container
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask a clinical decision-support question about this assessment...")
    
    prompt_to_send = selected_prompt or user_input

    if prompt_to_send:
        # Append User Message
        st.session_state.chat_history.append({"role": "user", "content": prompt_to_send})
        with st.chat_message("user"):
            st.markdown(prompt_to_send)

        # Generate AI Response
        with st.chat_message("assistant"):
            with st.spinner("Generating clinical review response..."):
                response_text = generate_ai_response(
                    prompt_to_send,
                    assessment,
                    st.session_state.chat_history,
                    st.session_state.what_if_data
                )
                st.markdown(response_text)
                st.session_state.chat_history.append({"role": "assistant", "content": response_text})

else:
    st.info("👈 Please complete the Patient Assessment form above and click **'Analyze Cardiovascular Risk'** to view risk assessment results, model comparisons, explainability graphs, and access the AI Assistant.")
