# CairoGo – Machine Learning & Decision Intelligence

CairoGo is a team-based Machine Learning project focused on improving ride-hailing operations through trip failure prediction, data analysis, and decision optimization.

The project analyzes historical trip data, predicts the probability of trip failures, and recommends operational actions to reduce potential failures while considering budget and operational capacity constraints.

## Project Objectives

- Predict the probability of ride-hailing trip failures.
- Analyze customer, driver, and trip-related patterns.
- Compare Machine Learning models and evaluate their performance.
- Optimize operational decisions based on predicted failure probabilities.
- Visualize predictions, decisions, and analytical insights through an interactive dashboard.

## Technologies Used

- **Python** – Main programming language.
- **Pandas & NumPy** – Data processing and analysis.
- **Scikit-learn** – Machine Learning model development and evaluation.
- **FastAPI** – Backend API for model predictions and decision-related functionality.
- **Streamlit** – Interactive dashboard.
- **Docker** – Application containerization and deployment.

## Project Features

### 1. Data Processing & Analysis
- Prepare and clean the provided datasets.
- Analyze trip, customer, and driver information.
- Extract relevant features for Machine Learning.

### 2. Machine Learning
- Train and compare different classification models.
- Predict trip failure probabilities.
- Evaluate model performance using appropriate metrics.

### 3. Decision Optimization
- Use predicted failure probabilities to support operational decisions.
- Recommend actions such as:
  - Contact Customer
  - Reassign Driver
  - Offer Incentive
  - No Action
- Consider budget and operational capacity constraints.

### 4. FastAPI Service
- Expose prediction functionality through API endpoints.
- Integrate the trained model with the backend service.
- Provide an interface for interacting with the prediction system.

### 5. Interactive Dashboard
- Display model results and analytical insights.
- Visualize predicted failures and recommended actions.
- Present decision statistics and operational summaries.

## Running the Project

### 1. Clone the Repository

```bash
git clone https://github.com/a-ahmed11/CairoGo-ML-Project.git
cd CairoGo-ML-Project
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Dashboard

From the project directory:

```bash
cd team
streamlit run dashboard/app.py
```

### 5. Run the API

From the `team` directory, follow the instructions in `service/README_SERVICE.md` to start the FastAPI service and access its Swagger documentation.

## Important Note

The project's estimated benefits are based on simulated assumptions and the implemented decision policy. They should not be interpreted as measured real-world financial results.

## Acknowledgment

Thanks to all team members for their collaboration and contributions throughout the project.

---

**CairoGo – Turning Machine Learning Predictions into Operational Decisions.**
