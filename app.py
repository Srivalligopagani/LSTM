# app.py
import streamlit as st
import numpy as np
import torch
import torch.nn as nn
import joblib
import matplotlib.pyplot as plt

# Re-declare the model architecture so PyTorch can load the weights
class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=1):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        return self.fc(out[:, -1, :])

# Load resources with caching so they don't reload on every click
@st.cache_resource
def load_resources():
    scaler = joblib.load('scaler.pkl')
    model = LSTMModel()
    model.load_state_dict(torch.load('lstm_model.pth'))
    model.eval()
    return model, scaler

try:
    model, scaler = load_resources()
except FileNotFoundError:
    st.error("Missing model files! Please run `python train.py` first to generate 'lstm_model.pth' and 'scaler.pkl'.")
    st.stop()

# Streamlit UI
st.title("📈 LSTM Time-Series Forecaster")
st.write("Input a historical sequence of numbers, and the trained LSTM will predict the next step.")

# Default demo sequence (20 points matching our training SEQ_LENGTH)
demo_seq = "0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.8, 0.6, 0.3, 0.0, -0.3, -0.6, -0.8, -0.9, -0.8, -0.6, -0.3, 0.0, 0.3, 0.5"

user_input = st.text_area("Enter exactly 20 comma-separated numbers:", value=demo_seq)

if st.button("Forecast Next Value"):
    try:
        # 1. Parse and validate input
        input_list = [float(x.strip()) for x in user_input.split(",")]
        
        if len(input_list) != 20:
            st.error(f"Expected exactly 20 values, but got {len(input_list)}. Please adjust your input.")
        else:
            # 2. Preprocess data
            sequence = np.array(input_list).reshape(-1, 1)
            scaled_sequence = scaler.transform(sequence)
            
            # Convert to PyTorch tensor format: (batch_size, seq_len, num_features)
            input_tensor = torch.tensor(scaled_sequence, dtype=torch.float32).unsqueeze(0)
            
            # 3. Inference
            with torch.no_grad():
                scaled_prediction = model(input_tensor)
                
            # Inverse scale to get actual value
            prediction = scaler.inverse_transform(scaled_prediction.numpy())[0][0]
            
            # 4. Display Results
            st.success(f"🔮 **Predicted Next Value:** {prediction:.4f}")
            
            # 5. Plotting
            fig, ax = plt.subplots(figsize=(10, 4))
            # Plot historical sequence
            ax.plot(range(len(input_list)), input_list, label="Historical Input Data", marker='o', color='#1f77b4')
            # Plot prediction point
            ax.scatter(len(input_list), prediction, label="LSTM Prediction", color='red', s=100, zorder=5)
            
            ax.set_title("Time-Series Forecast Visualization")
            ax.set_xlabel("Time Steps")
            ax.set_ylabel("Value")
            ax.legend()
            ax.grid(True, linestyle='--', alpha=0.6)
            
            st.pyplot(fig)
            
    except ValueError:
        st.error("Invalid formatting. Ensure your input contains only numbers separated by commas.")