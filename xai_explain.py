'''import pandas as pd
import joblib
import shap
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
import os

# Set non-interactive matplotlib backend
plt.switch_backend('agg')

# Create output directory
output_dir = "explanations"
os.makedirs(output_dir, exist_ok=True)

# Load model and data
try:
    model = joblib.load('heart_model.pkl')
    X_train = pd.read_csv('X_train.csv')
    X_test = pd.read_csv('X_test.csv')
except FileNotFoundError as e:
    print(f"Error: {e}")
    exit(1)

# Drop any extra index column
if 'Unnamed: 0' in X_test.columns:
    X_test = X_test.drop(columns=['Unnamed: 0'])

# Print X_test columns for debugging
print("X_test columns:", list(X_test.columns))

# Define feature names (from UCI Heart Disease dataset)
feature_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

# Check if X_test has the correct number of columns
if X_test.shape[1] == len(feature_names):
    print(f"X_test has {X_test.shape[1]} columns, matching feature_names. Assigning feature names to X_test columns.")
    X_test.columns = feature_names
else:
    raise ValueError(f"X_test has {X_test.shape[1]} columns, but {len(feature_names)} features are expected. Please verify X_test.csv or regenerate it with correct columns.")

# Verify feature names match X_test columns
missing_features = [f for f in feature_names if f not in X_test.columns]
if missing_features:
    print(f"Error: X_test is missing features: {missing_features}")
    print("Available columns in X_test:", list(X_test.columns))
    raise ValueError(f"X_test is missing features: {missing_features}. Please ensure X_test.csv contains the correct columns.")

# SHAP Global Explanation
try:
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    print("X_test shape:", X_test.shape)
    print("shap_values shape:", shap_values.shape)
    
    # For binary classification with 3D shap_values (n_samples, n_features, n_classes)
    if len(shap_values.shape) == 3 and shap_values.shape[2] == 2:
        # Plot for class 1 (Disease)
        shap.summary_plot(shap_values[:, :, 1], X_test, feature_names=feature_names, show=False)
    else:
        # Fallback for unexpected shap_values format
        shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=False)
    
    plt.savefig(os.path.join(output_dir, 'shap_summary.png'))
    plt.close()
except Exception as e:
    print(f"Error in SHAP explanation: {e}")
    exit(1)

# LIME Local Explanation
try:
    if not hasattr(model, 'predict_proba'):
        raise AttributeError("Model does not support predict_proba.")
    lime_explainer = lime.lime_tabular.LimeTabularExplainer(
        X_train.values, 
        feature_names=feature_names, 
        class_names=['No Disease', 'Disease'], 
        mode='classification'
    )
    instance = X_test.iloc[0]
    exp = lime_explainer.explain_instance(instance.values, model.predict_proba, num_features=5)
    exp.save_to_file(os.path.join(output_dir, 'lime_explanation.html'))
except Exception as e:
    print(f"Error in LIME explanation: {e}")
    exit(1)'''
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import lime
import lime.lime_tabular
import shap
import os
import ollama
import pyttsx3

# ==================== Setup ====================
feature_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

output_dir = "explanations"
os.makedirs(output_dir, exist_ok=True)

# Voice setup
engine = pyttsx3.init()
engine.setProperty('rate', 160)
engine.setProperty('volume', 0.9)

print("✅ Voice engine ready.")

# Load model and data
model = joblib.load('heart_model.pkl')
X_test = pd.read_csv('X_test.csv')

if 'Unnamed: 0' in X_test.columns:
    X_test = X_test.drop(columns=['Unnamed: 0'])
X_test.columns = feature_names

print("✅ Data and model loaded.")

# ==================== SHAP & LIME ====================
print("\nGenerating SHAP summary plot...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test.iloc[:100])

shap.summary_plot(shap_values, X_test.iloc[:100], feature_names=feature_names, show=False)
plt.savefig(f"{output_dir}/shap_summary.png", bbox_inches='tight', dpi=300)
plt.close()
print(f"SHAP saved → {output_dir}/shap_summary.png")

print("\nGenerating LIME explanation...")
explainer_lime = lime.lime_tabular.LimeTabularExplainer(
    X_test.values,
    feature_names=feature_names,
    class_names=['No Heart Disease', 'Heart Disease'],
    mode='classification'
)

i = 0
exp = explainer_lime.explain_instance(X_test.iloc[i].values, model.predict_proba)
exp.save_to_file(f"{output_dir}/lime_explanation.html")
print(f"LIME saved → {output_dir}/lime_explanation.html")

# ==================== AI Explanation (Ultra Light) ====================
print("\n🤖 AI Assistant is thinking... (using 1B model)")

prompt = f"""
You are a helpful medical AI explaining a heart disease prediction project.

Features: {', '.join(feature_names)}

SHAP shows global importance. LIME explains one patient (number {i}).

Explain simply:
1. Top 3-4 most important risk factors from SHAP.
2. What LIME says about this patient.
3. Short conclusion of the project.

Use bullet points. Keep under 250 words.
"""

try:
    response = ollama.chat(
        model='llama3.2:1b',      # Very small model
        messages=[{'role': 'user', 'content': prompt}]
    )
    ai_explanation = response['message']['content']
except Exception as e:
    ai_explanation = f"AI Error: {e}\nMake sure you ran 'ollama pull llama3.2:1b'"

# Print and Save
print("\n" + "="*70)
print("🤖 AI VOICE ASSISTANT EXPLANATION")
print("="*70)
print(ai_explanation)
print("="*70)

with open(f"{output_dir}/ai_explanation.txt", "w", encoding="utf-8") as f:
    f.write(ai_explanation)

# Speak
print("\n🔊 Speaking now...")
engine.say("Here is the explanation of the heart disease prediction model.Top 3-4 Most Important Risk Factors from SHAP:**")


engine.runAndWait()
engine.say(ai_explanation)
engine.runAndWait()

print("\n✅ Done! Check the 'explanations' folder.")
#rint(f"Explanations generated! Check {output_dir}/shap_summary.png and {output_dir}/lime_explanation.html.")