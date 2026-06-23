# 🚦 ASTraM AI Command Center
**Predictive Event-Driven Congestion Intelligence**

![Traffic Dashboard](Snapshot_4_Prediction_Output.png)

> **Flipkart Gridlock Hackathon 2.0 - Prototype Submission**
> 
> *Team: Mahir Desai (Team Leader), Devansh Shukla, Jawalkar Balaji Rao, Rimmalapudi Ravichandra*

---

## 📖 The Problem
During unplanned events (political rallies, festivals, accidents), the Bengaluru Traffic Police currently deploy resources **reactively**. This results in localized traffic breakdowns rapidly scaling into city-wide gridlock because resource deployment is purely experience-driven and the event impact is not quantified in advance.

## 🚀 Our Solution: AI Dispatch Simulator
Our solution is the **ASTraM AI Command Center**—a proactive, predictive Machine Learning dashboard. 
We trained an **XGBoost Regressor and Classifier** on historical ASTraM telemetry data to predict exactly how long a traffic jam will last and what resources are required to mitigate it.

### ✨ Key Differentiators
1. **Predictive Simulator:** Enter an upcoming event's details, and the AI forecasts the exact clearance time in minutes.
2. **Automated Resource Dispatch:** The AI automatically calculates the precise number of Traffic Officers and Barricades required to contain the incident.
3. **Explainable AI (SHAP):** We implemented SHAP waterfall charts so commanders understand exactly *why* the AI made its prediction. No black boxes.
4. **Ripple Radius:** The system visually maps the spatial 'blast radius' of the congestion onto a live Folium map.

---

## 🧠 System Architecture

```mermaid
classDiagram
    class ASTraM_Telemetry {
        +DateTime start_datetime
        +Float latitude
        +Float longitude
        +String event_cause
    }
    class FeatureEngineering {
        +cyclical_time_encoding()
        +geospatial_distance_calc()
        +label_encoding()
    }
    class MachineLearningEngine {
        +XGBRegressor duration_model
        +XGBClassifier severity_model
    }
    class AI_Command_Center_UI {
        +Int predicted_duration_minutes
        +DispatchPlan resource_allocation
        +FoliumMap ripple_radius
        +SHAP_Analysis explainability
    }
    ASTraM_Telemetry --> FeatureEngineering : Raw Data
    FeatureEngineering --> MachineLearningEngine : Processed Features
    MachineLearningEngine --> AI_Command_Center_UI : Inference
```

---

## 🛠️ Technology Stack
- **Machine Learning:** XGBoost (Regressor & Classifier), Scikit-Learn
- **Explainability:** SHAP (SHapley Additive exPlanations)
- **Data Processing:** Pandas, NumPy
- **Frontend / UI:** Streamlit, Plotly, Folium (Geospatial Mapping)

---

## 💻 Instructions to Run

1. Ensure Python 3.9+ is installed on your machine.
2. Clone this repository and navigate to the root directory.
3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Launch the AI Command Center dashboard:
   ```bash
   streamlit run app.py
   ```
5. A browser window will automatically open at `http://localhost:8501`. Navigate to the **"AI Dispatch Simulator"** tab and click **"Run AI Dispatch Prediction"** to test the ML models!

---

## 📸 Snapshots

### 1. Historical Hotspots Heatmap
![Map](Snapshot_1_Historical_Map.png)

### 2. Predictive AI Dispatch Simulator
![Simulator](Snapshot_3_Simulator_Input.png)
