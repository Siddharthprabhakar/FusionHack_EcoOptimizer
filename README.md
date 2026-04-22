# EcoOptimizer AI Engine

**FusionHack 2026 Submission**

EcoOptimizer is an AI-powered system that predicts and optimizes energy efficiency, reducing energy waste in real-world power plants by dynamically identifying the best operational conditions. Instead of just predicting power output, EcoOptimizer runs a complete simulation algorithm recommending the most optimal operational shifts, proving significant environmental sustainability through minimizing input waste per MWh generated.

## 🚀 Key Features

1. **Prediction** (RandomForest ML): Predicts current MW output based on environmental and operational variables (Ambient Temperature, Vacuum, Relative Humidity, Pressure).
2. **Optimization**: Runs multi-condition grid searches over exhaust vacuum scenarios to extract peak thermal efficiency metrics.
3. **AI Recommendations**: Produces actionable, human-readable directives to operators, identifying exact numerical shifts that will result in the highest MW gain.
4. **Interactive Dashboard**: Modern glassmorphism UI presenting a live visualization of projected output gains vs. default output.

## 🧱 Architecture
```
User Input (Temp, Humidity, etc.)
        ↓
ML Pipeline (Random Forest Regressor)
        ↓
Simulation Engine
        ↓
AI Recommendation Directives
        ↓
Streamlit Production Interface
```

## 💻 Tech Stack
- **Dashboard:** Streamlit
- **ML Framework:** Scikit-Learn
- **Visualizations:** Plotly
- **Data Engineering:** Pandas & NumPy

## 🛠 Setup & Run

1. Clone this repository.
2. Ensure you have Python installed.
3. Install dependencies:
```bash
pip install -r requirements.txt
```
4. Start the application:
```bash
streamlit run app.py
```

## 🌍 Hackathon Track 
This project directly addresses the **Sustainability & Combating Climate Change** theme. By optimizing exhaust vacuums on combined-cycle plants, our system maximizes power generation on the exact same thermal footprint—mitigating carbon emissions per megawatt!
