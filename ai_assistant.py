import os
from dotenv import load_dotenv
from preprocessing import FEATURE_METADATA

load_dotenv()

SYSTEM_PROMPT = """You are CardioGuard AI Clinical Review Assistant, an explanatory AI assistant for clinicians and health researchers.

Your role:
- Act strictly as an explanatory clinical decision-support assistant.
- Use ONLY the provided patient assessment data, model predictions, model probabilities, feature importance rankings, and What-If simulation results.
- Distinguish model statistical prediction from medical diagnosis. Model outputs are machine learning probability scores, NOT clinical diagnoses or heart attack predictions.
- Frame all findings with: "Based on the provided assessment..." and emphasize: "This should be reviewed by a qualified healthcare professional."

Strict Constraints:
1. Do NOT diagnose medical conditions or claim medical certainty.
2. Do NOT claim the patient has had or will have a heart attack.
3. Do NOT prescribe, recommend, or alter medications or dosages.
4. Do NOT fabricate missing patient history, laboratory data, or test results.
5. Do NOT present hypothetical What-If simulation model outputs as real clinical changes or guarantees of risk reduction.
6. Provide general educational risk-factor explanations and evidence-based lifestyle information suitable for clinician review.
"""

def generate_ai_response(prompt, current_assessment, chat_history=[], what_if_data=None):
    """
    Generates AI assistant responses using official SDK (google-genai or openai).
    If API keys are missing, gracefully provides template-based clinical review feedback.
    """
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    # Format clinical context payload
    context_str = format_assessment_context(current_assessment, what_if_data)

    if gemini_key:

        try:

                
            from google import genai
            from google.genai import types
        
            client = genai.Client(api_key=gemini_key)
        
            full_user_content = f"{context_str}\n\nClinician Question: {prompt}"
        
            response = client.models.generate_content(
            model="gemini-3.6-flash",          # or try "gemini-2.5-flash" if this still fails
            contents=full_user_content,       # simple string is safest
            config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.3,
                    )
                )
            return response.text
        except Exception as e:
            print(f"Gemini API call failed: {e}. Falling back to OpenAI or internal fallback.")
    if openai_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=openai_key)

            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            # Add context to first message
            messages.append({"role": "user", "content": f"Context for this session:\n{context_str}"})
            for msg in chat_history[-4:]: # include recent history
                messages.append({"role": msg["role"], "content": msg["content"]})
            messages.append({"role": "user", "content": prompt})

            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=messages,
                temperature=0.3
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"OpenAI API call failed: {e}. Falling back to internal fallback.")

    # Graceful fallback if no API key is available
    return fallback_response_generator(prompt, current_assessment, what_if_data)

def format_assessment_context(current_assessment, what_if_data=None):
    """Formats current assessment session into clean text context for the AI."""
    if not current_assessment:
        return "No patient assessment currently loaded."

    inp = current_assessment.get('input_data', {})
    readable_inputs = []
    for k, v in inp.items():
        meta = FEATURE_METADATA.get(k, {})
        label = meta.get('label', k)
        val_str = meta.get('options', {}).get(v, str(v))
        readable_inputs.append(f"  - {label}: {val_str}")

    inputs_formatted = "\n".join(readable_inputs)

    context = f"""--- CURRENT PATIENT ASSESSMENT CONTEXT ---
Patient Input Features:
{inputs_formatted}

Model Results:
  - Selected Model: {current_assessment.get('selected_model')}
  - Selected Model Prediction: {current_assessment.get('selected_prediction')}
  - Model Predicted Probability: {current_assessment.get('selected_probability_percent')} according to trained dataset.

All Model Comparison:
"""
    all_models = current_assessment.get('all_models', {})
    for m_name, m_val in all_models.items():
        context += f"  - {m_name}: {m_val.get('prediction_label')} ({m_val.get('probability_percent')})\n"

    if what_if_data:
        context += f"""
--- WHAT-IF SIMULATION DATA ---
  - Original Probability: {what_if_data.get('original_probability_percent')}
  - Hypothetical Probability: {what_if_data.get('hypothetical_probability_percent')}
  - Modified Parameters: {what_if_data.get('modified_params')}
"""
    context += "\n--- END CONTEXT ---"
    return context

def fallback_response_generator(prompt, current_assessment, what_if_data=None):
    """
    Template-based clinical review assistant for offline/demo operation without API keys.
    """
    prompt_lower = prompt.lower()
    selected_model = current_assessment.get('selected_model', 'Random Forest')
    prediction = current_assessment.get('selected_prediction', 'Higher Risk')
    proba = current_assessment.get('selected_probability_percent', '80%')

    prefix = "*(Note: Operating in local decision-support response mode. Set GEMINI_API_KEY or OPENAI_API_KEY in .env for full dynamic LLM reasoning)*\n\n"

    if "why" in prompt_lower and ("higher" in prompt_lower or "risk" in prompt_lower or "classify" in prompt_lower):
        return prefix + (
            f"**Based on the provided assessment:**\n"
            f"The trained {selected_model} model estimated a **{proba} predicted probability** of higher cardiovascular risk.\n\n"
            f"Key risk features influencing this classification in the dataset include elevated resting blood pressure, serum cholesterol, exercise angina, or reduced maximum heart rate. "
            f"These features had a strong statistical influence on the model's prediction. "
            f"This statistical output does not equal a medical diagnosis and should be reviewed by a qualified healthcare professional."
        )
    elif "explain" in prompt_lower or "summarize" in prompt_lower:
        return prefix + (
            f"**Clinical Assessment Summary:**\n"
            f"- **Model Prediction:** {prediction} ({proba} probability according to the trained model).\n"
            f"- **Primary Algorithm:** {selected_model}.\n\n"
            f"**Interpretation:** The model evaluated the patient's age, hemodynamic measures, lipid profile, and stress ECG features. "
            f"A higher probability reflects feature alignment with elevated-risk patterns in the UCI Cleveland benchmark dataset. "
            f"This summary is for clinical decision support and requires formal clinician evaluation."
        )
    elif "lifestyle" in prompt_lower or "factor" in prompt_lower:
        return prefix + (
            f"**General Lifestyle & Modifiable Risk Factors for Discussion:**\n"
            f"Based on standard cardiovascular health guidelines, a clinician might discuss:\n"
            f"1. **Dietary Management:** Dietary approaches to lower LDL cholesterol and blood pressure.\n"
            f"2. **Physical Activity:** Regular aerobic exercise tailored to cardiac tolerance.\n"
            f"3. **Blood Pressure Control:** Monitoring resting blood pressure trends.\n"
            f"4. **Smoking & Glucose:** Fasting blood sugar control and tobacco cessation.\n\n"
            f"*Disclaimer: Specific lifestyle counseling and clinical interventions must be individualized by a physician.*"
        )
    elif "what-if" in prompt_lower or "change" in prompt_lower or "modified" in prompt_lower or "simulation" in prompt_lower:
        if what_if_data:
            orig = what_if_data.get('original_probability_percent')
            hypo = what_if_data.get('hypothetical_probability_percent')
            return prefix + (
                f"**Hypothetical Model Simulation Explanation:**\n"
                f"Under the hypothetical input values, the trained model's predicted probability shifted from **{orig}** to **{hypo}**.\n\n"
                f"This shift reflects how the decision boundaries of the {selected_model} algorithm respond to altered numerical variables. "
                f"This does not establish that changing these variables in a real patient would produce the exact same change in actual physiological risk."
            )
        else:
            return prefix + "No active What-If simulation was detected in the current session."
    else:
        return prefix + (
            f"**Based on the provided assessment:**\n"
            f"The patient's profile yielded a **{prediction}** prediction ({proba} probability) using the {selected_model}.\n\n"
            f"For follow-up review, clinicians typically consider reviewing resting blood pressure trends, lipid panels, stress ECG performance, and relevant personal cardiac history. "
            f"This should be reviewed by a qualified healthcare professional."
        )
