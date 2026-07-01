import os
import pickle
import numpy as np
import pandas as pd
import gradio as gr
import plotly.graph_objects as go

def load_model_artifacts(models_dir='models'):
    """Load all saved model artifacts"""
    try:
        with open(os.path.join(models_dir, 'gradient_boosting_model.pkl'), 'rb') as f:
            model = pickle.load(f)
        with open(os.path.join(models_dir, 'scaler.pkl'), 'rb') as f:
            scaler = pickle.load(f)
        with open(os.path.join(models_dir, 'optimal_threshold.pkl'), 'rb') as f:
            threshold = pickle.load(f)
        with open(os.path.join(models_dir, 'feature_columns.pkl'), 'rb') as f:
            feature_columns = pickle.load(f)
        return model, scaler, threshold, feature_columns
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please run `python src/train.py` first to generate model files.")
        return None, None, None, None

# Load models at startup
model, scaler, threshold, feature_columns = load_model_artifacts()

def predict_failure(temperature, vibration, rpm, power_consumption,
                   operating_hours, motor_current, bearing_temperature,
                   noise_level, yarn_tension):
    if model is None:
        return "⚠️ Model not loaded. Please train the model first.", None, None

    input_data = np.array([[
        temperature, vibration, rpm, power_consumption,
        operating_hours, motor_current, bearing_temperature,
        noise_level, yarn_tension
    ]])
    
    input_scaled = scaler.transform(input_data)
    probability = model.predict_proba(input_scaled)[0, 1]
    prediction = 1 if probability >= threshold else 0

    if prediction == 1:
        status = "🚨 **FAILING** - Immediate Maintenance Required!"
        recommendation = """
        ### ⚠️ Recommended Actions:
        - Schedule immediate maintenance inspection
        - Monitor machine closely until serviced
        - Prepare replacement parts if needed
        - Consider reducing production load
        """
    else:
        if probability > 0.3:
            status = "⚠️ **HEALTHY** - But Monitor Closely"
            recommendation = """
            ### 📋 Recommended Actions:
            - Schedule preventive maintenance soon
            - Increase monitoring frequency
            - Check for early warning signs
            """
        else:
            status = "✅ **HEALTHY** - Operating Normally"
            recommendation = """
            ### ✓ Recommended Actions:
            - Continue normal operations
            - Follow regular maintenance schedule
            - Monitor during routine inspections
            """

    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = probability * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Failure Probability (%)", 'font': {'size': 24}},
        delta = {'reference': threshold * 100, 'increasing': {'color': "red"}},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 30], 'color': 'lightgreen'},
                {'range': [30, threshold*100], 'color': 'lightyellow'},
                {'range': [threshold*100, 100], 'color': 'lightcoral'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': threshold * 100
            }
        }
    ))
    fig.update_layout(height=400, font={'color': "darkblue", 'family': "Arial"})

    feature_importance = model.feature_importances_
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        x=feature_columns,
        y=feature_importance,
        name='Feature Importance',
        marker_color='lightblue',
        text=[f'{val:.3f}' for val in feature_importance],
        textposition='auto',
    ))
    fig2.update_layout(
        title="Feature Importance in Prediction",
        xaxis_title="Features",
        yaxis_title="Importance Score",
        height=400,
        showlegend=False,
        xaxis_tickangle=-45
    )

    details = f"""
    ### 📊 Prediction Details
    **Status:** {status}
    **Failure Probability:** {probability:.1%}
    **Decision Threshold:** {threshold:.1%}
    
    ---
    {recommendation}
    """
    return details, fig, fig2

def batch_predict(file):
    if model is None:
        return "⚠️ Model not loaded. Please train the model first.", None
    if file is None:
        return "Please upload a CSV file.", None

    try:
        df = pd.read_csv(file.name)
        missing_cols = [col for col in feature_columns if col not in df.columns]
        if missing_cols:
            return f"Error: Missing columns in CSV: {missing_cols}", None

        X = df[feature_columns]
        X_scaled = scaler.transform(X)
        probabilities = model.predict_proba(X_scaled)[:, 1]
        predictions = (probabilities >= threshold).astype(int)

        df['Failure_Probability'] = probabilities
        df['Prediction'] = predictions
        df['Status'] = df['Prediction'].map({0: 'Healthy', 1: 'Failing'})

        output_file = 'predictions_output.csv'
        df.to_csv(output_file, index=False)

        total = len(df)
        failing = (predictions == 1).sum()
        healthy = total - failing

        summary = f"""
        ### 📊 Batch Prediction Results
        **Total Machines Analyzed:** {total}
        **Healthy Machines:** {healthy} ({healthy/total*100:.1f}%)
        **Failing Machines:** {failing} ({failing/total*100:.1f}%)
        **Average Failure Probability:** {probabilities.mean():.1%}
        
        ---
        ✅ Results ready for download! Download the file below.
        
        ### ⚠️ High-Risk Machines (Top 5):
        """
        high_risk = df.nlargest(5, 'Failure_Probability')[['Failure_Probability', 'Status'] + feature_columns[:3]]
        summary += "\n" + high_risk.to_markdown(index=False)
        return summary, output_file
    except Exception as e:
        return f"Error processing file: {str(e)}", None

# Build Gradio UI
with gr.Blocks(title="Textile Machine Failure Prediction", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🏭 Textile Machine Failure Prediction System")
    
    with gr.Tabs():
        # Tab 1: Single Prediction
        with gr.Tab("🔍 Single Machine Prediction"):
            gr.Markdown("### Enter machine sensor readings below:")
            with gr.Row():
                with gr.Column():
                    temp = gr.Slider(50, 130, 75, step=0.1, label="🌡️ Temperature (°C)")
                    vib = gr.Slider(0.5, 10, 2.5, step=0.1, label="📳 Vibration Level")
                    rpm = gr.Slider(1500, 2100, 1800, step=10, label="⚙️ RPM")
                with gr.Column():
                    pwr = gr.Slider(20, 70, 40, step=0.5, label="⚡ Power Consumption (kW)")
                    hrs = gr.Slider(100, 20000, 5000, step=100, label="⏱️ Operating Hours")
                    cur = gr.Slider(70, 180, 110, step=1, label="🔌 Motor Current (A)")
            with gr.Row():
                brg = gr.Slider(45, 120, 70, step=0.5, label="🌡️ Bearing Temperature (°C)")
                noi = gr.Slider(55, 100, 75, step=0.5, label="🔊 Noise Level (dB)")
                trn = gr.Slider(250, 550, 400, step=5, label="🧵 Yarn Tension (N)")
            
            predict_btn = gr.Button("🔮 Predict Failure Risk", variant="primary", size="lg")
            
            with gr.Row():
                with gr.Column():
                    res_text = gr.Markdown()
                with gr.Column():
                    gauge_plt = gr.Plot()
            feat_plt = gr.Plot()
            
            predict_btn.click(
                fn=predict_failure,
                inputs=[temp, vib, rpm, pwr, hrs, cur, brg, noi, trn],
                outputs=[res_text, gauge_plt, feat_plt]
            )

        # Tab 2: Batch Prediction
        with gr.Tab("📊 Batch Prediction"):
            gr.Markdown("### Upload a CSV file containing machine data for batch processing.")
            gr.Markdown("The CSV must include the following columns: " + ", ".join(feature_columns) if feature_columns else "Model not loaded.")
            with gr.Row():
                with gr.Column():
                    file_input = gr.File(label="Upload CSV", file_types=[".csv"])
                    batch_btn = gr.Button("🚀 Run Batch Prediction", variant="primary")
                with gr.Column():
                    batch_res_text = gr.Markdown()
                    file_output = gr.File(label="Download Predictions")
                    
            batch_btn.click(
                fn=batch_predict,
                inputs=[file_input],
                outputs=[batch_res_text, file_output]
            )

        # Tab 3: Model Info
        with gr.Tab("ℹ️ Model Information"):
            threshold_disp = f"{threshold:.3f}" if threshold is not None else 'N/A'
            feat_count = len(feature_columns) if feature_columns is not None else 'N/A'
            gr.Markdown(f"""
            ### 🤖 Model Details
            **Model Type:** Gradient Boosting Classifier
            **Decision Threshold:** {threshold_disp}
            **Number of Features:** {feat_count}
            
            ### ⚙️ Maintenance Recommendations
            **For Failing Predictions:** Inspect machine immediately. Prepare replacement parts.
            **For High-Risk Predictions (30-50%):** Increase monitoring frequency.
            **For Healthy Predictions (<30%):** Continue normal operations.
            """)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
