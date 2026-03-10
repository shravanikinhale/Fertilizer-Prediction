# Fertilizer Recommendation System

A simple **Machine Learning** based project that recommends the best **fertilizer**
based on soil and environmental conditions.

The model uses:
- Temperature
- Humidity
- Soil moisture
- Soil type
- Crop type
- Nitrogen (N)
- Phosphorous (P)
- Potassium (K)

to predict the target label: **Fertilizer_Name**.

---

## Technologies Used

- Python
- Pandas
- Scikit-learn (Decision Tree, Random Forest)
- Matplotlib & Seaborn
- Streamlit (for web UI)
- Joblib (for saving the model and encoders)

---

## Project Structure

data/
  fertilizer_data.csv
model/
  train_model.py
  fertilizer_model.pkl      # generated after training
  encoder.pkl               # generated after training
app/
  app.py
utils/
  helper_functions.py
notebooks/
  analysis.ipynb
requirements.txt
README.md
main.py

