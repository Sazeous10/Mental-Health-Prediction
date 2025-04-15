
---

# 🧠 Mental Health Prediction using ML & Explainable AI

This project provides an early mental health assessment tool by combining **machine learning**, **facial expression analysis**, and **explainable AI** to predict potential mental health disorders and offer actionable insights to users.

---

## 📌 Overview

The system captures the user's **facial expressions** through a webcam and collects their **self-reported responses** to mental health-related questions. These two data streams are then processed using a combination of deep learning and boosting models to predict mental health conditions such as:

- Bipolar Type-1  
- Bipolar Type-2  
- Depression  
- Normal (No signs of disorder)

It goes beyond prediction by integrating **Explainable AI (XAI)** techniques to help users understand **why** a particular result was given — offering transparency and trust in the system.

---

## 🔍 Features

### 🎯 Mental Health Disorder Prediction
- Utilizes user-inputted symptom data and facial expression features.
- Employs machine learning (XGBoost) for high-accuracy classification of mental disorders.

### 🧠 Facial Expression Recognition
- A **Convolutional Neural Network (CNN)** extracts facial features and predicts emotional state.
- These features contribute to the interpretation of user well-being.

### 🤖 Explainable AI Integration

| Technique | Purpose |
|----------|---------|
| **LIME** | Explains how **facial muscle features** influence the predicted facial expression. |
| **SHAP** | Shows **how each user response** and symptom input affects the final disorder prediction. |

These insights are presented visually to the user using **SHAP waterfall plots** and **LIME visualization charts**.

### 🧘‍♀️ Counterfactual Suggestions
Based on the predicted condition, the system suggests:
- Recommended exercises and yoga techniques.
- Option to connect with a **medical professional** for consultation.

---

## 🛠️ Tech Stack

- **Python**
- **Streamlit** (User Interface)
- **OpenCV**, **Pillow** (Image Handling)
- **TensorFlow / Keras** (CNN for Facial Expression Recognition)
- **XGBoost** (Mental Disorder Classification)
- **SHAP**, **LIME** (Explainability)
- **Matplotlib / Seaborn** (Visualizations)

---

## 🧪 How It Works

1. **Capture User Image:**  
   Facial expression is captured using the webcam.

2. **Facial Expression Analysis:**  
   CNN processes facial features to predict current emotional state.

3. **Questionnaire Input:**  
   User fills a short survey about their mental health symptoms.

4. **Mental Health Prediction:**  
   Responses are encoded and passed to a trained ML model to predict mental disorder.

5. **Explanation & Insights:**  
   SHAP and LIME are used to visualize contributing factors behind predictions.

6. **Actionable Feedback:**  
   Based on prediction, users receive guidance — exercises, yoga, or medical consultation links.

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install -r requirements.txt
```

### Run the App

```bash
streamlit run app.py
```

---

## 📸 Screenshots

(Add UI screenshots and visualizations here)

---

## 📚 References

- SHAP: https://github.com/slundberg/shap  
- LIME: https://github.com/marcotcr/lime  
- XGBoost: https://xgboost.readthedocs.io/
- TensorFlow CNN: https://www.tensorflow.org/tutorials/images/cnn
- Streamlit: https://streamlit.io/

---

## 📬 Contact

For collaboration, feedback, or queries:  
**Email:** sniperranjit10@gmail.com  
**LinkedIn:** [Ranjit Raj Nahak](https://www.linkedin.com/in/ranjit-raj-nahak-9abb23231/)

---
