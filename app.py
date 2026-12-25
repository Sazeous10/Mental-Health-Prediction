from facial_expression_recognition import *
from Backend import *
from database import *
from report_generator import *

import streamlit as st

import cv2
import numpy as np
from PIL import Image
import os

# Navigation
st.set_page_config(page_title="Mental Health App", layout="wide")

# Initialize session state for tab selection
if "tab" not in st.session_state:
    st.session_state.tab = "Mental Health Prediction"

# Use tighter column layout
col1, col2, col3, col4 = st.columns([1, 1, 1, 1])

with col1:
    if st.button("🧠 Mental Health Prediction"):
        st.session_state.tab = "Mental Health Prediction"

with col2:
    if st.button("📊 Mental Health Report"):
        st.session_state.tab = "Mental Health Report"

with col3:
    if st.button("📅 Book Appointment"):
        st.session_state.tab = "Book Appointment"

with col4:
    if st.button("🧘‍♀️ Mental Health Sessions"):
        st.session_state.tab = "Mental Health Sessions"

# Custom tab styles
st.markdown(
    """
    <style>
    div[data-testid="column"] > div > button {
        width: 100%;
        height: 60px;
        border-radius: 10px;
        border: 2px solid #e6e6e6;
        font-size: 16px;
        font-weight: 600;
        color: #444;
        background-color: #f9f9f9;
        transition: 0.2s ease-in-out;
        margin-bottom: 10px;
    }
    div[data-testid="column"] > div > button:hover {
        border-color: #4a90e2;
        color: #4a90e2;
        background-color: #f0f8ff;
    }
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown("---")

# Tab 1: Mental Health Prediction
if st.session_state.tab == "Mental Health Prediction":
    # Title for the app
    st.markdown(
    "<h1 style='text-align: center;'>Mental Health Prediction</h1>",
    unsafe_allow_html=True
)


    # Function to get default values based on label
    def get_default_values(label):
        
        # Default all values to None (unselected)
        defaults = {
            "q1": None, "q2": None, "q3": None, "q4": None,
            "q5": None, "q6": None, "q7": None, "q8": None, "q9": None, "q10": None, 
            "q11": None, "q12": None, "q13": None, "q14": None,
            "q15": None, "q16": None, "q17": None
        }

        # Mental health based updates
        if label == "angry":
            defaults["q2"] = "Seldom"         # Euphoric
            defaults["q3"] = "Usually"        # Exhausted
            defaults["q4"] = "Usually"        # Sleep Disorder
            defaults["q10"] = "YES"           # Aggressive Response

        elif label == "disgust":
            defaults["q2"] = "Seldom"
            defaults["q3"] = "Sometimes"
            defaults["q4"] = "Sometimes"
            defaults["q10"] = "NO"

        elif label == "fear":
            defaults["q2"] = "Seldom"
            defaults["q3"] = "Usually"
            defaults["q4"] = "Usually"
            defaults["q10"] = "NO"

        elif label == "happy":
            defaults["q2"] = "Usually"
            defaults["q3"] = "Seldom"
            defaults["q4"] = "Seldom"
            defaults["q10"] = "NO"

        elif label == "neutral":
            defaults["q2"] = "Sometimes"
            defaults["q3"] = "Sometimes"
            defaults["q4"] = "Sometimes"
            defaults["q10"] = "NO"

        elif label == "sad":
            defaults["q2"] = "Seldom"
            defaults["q3"] = "Usually"
            defaults["q4"] = "Usually"
            defaults["q10"] = "NO"

        elif label == "surprise":
            defaults["q2"] = "Most-Often"
            defaults["q3"] = "Sometimes"
            defaults["q4"] = "Sometimes"
            defaults["q10"] = "NO"

        return defaults


    def user_interface(default_values):
        with st.form(key='mental_health_form'):

            # --- User Details ---
            st.markdown("<h2 style='text-align: center;'>Personal Information</h2>", unsafe_allow_html=True)

            full_name = st.text_input("Full Name")
            age = st.number_input("Age", min_value=0, max_value=120, step=1)
            gender = st.selectbox("Gender", ["Select", "Male", "Female", "Other"])
            contact = st.text_input("Contact Number")
            email = st.text_input("Email Address")

            st.markdown("---")

            # Section 1: Feelings and Emotions
            st.markdown("<h2 style='text-align: center;'>Section 1: Feelings and Emotions</h2>", unsafe_allow_html=True)
            st.markdown("<p style='text-align: center;'>How frequently have you experienced the following emotional states in recent weeks?</p>", unsafe_allow_html=True)


            def get_select_index(options, default):
                return options.index(default) if default in options else 0

            familiar_options = {
                "Almost Always": "Usually",
                "Occasionally": "Sometimes",
                "Rarely": "Seldom",
                "Frequently": "Most-Often"
            }

            display_options = ["Select an option"] + list(familiar_options.keys())
            reverse_options = {v: k for k, v in familiar_options.items()}

            def get_display_index(default_backend_value):
                friendly_value = reverse_options.get(default_backend_value, None)
                return display_options.index(friendly_value) if friendly_value in display_options else 0
            
            st.markdown("---")
            q1_display = st.selectbox("SADNESS:", display_options, index=get_display_index(default_values["q1"]))
            q1 = familiar_options[q1_display] if q1_display in familiar_options else None
            st.caption("Feeling down, blue, or emotionally heavy. This can indicate depressive moods if persistent.")
            st.markdown("---")

            q2_display = st.selectbox("EUPHORIC:", display_options, index=get_display_index(default_values["q2"]))
            q2 = familiar_options[q2_display] if q2_display in familiar_options else None
            st.caption("Feeling unusually elated or overly energetic, often without clear reason — may be linked to manic phases.")
            st.markdown("---")

            q3_display = st.selectbox("EXHAUSTED:", display_options, index=get_display_index(default_values["q3"]))
            q3 = familiar_options[q3_display] if q3_display in familiar_options else None
            st.caption("Physical or emotional fatigue not resolved by rest — a key indicator of burnout or depression.")
            st.markdown("---")

            q4_display = st.selectbox("SLEEP DISORDER:", display_options, index=get_display_index(default_values["q4"]))
            q4 = familiar_options[q4_display] if q4_display in familiar_options else None
            st.caption("Problems falling asleep, staying asleep, or waking up tired — can affect mental resilience.")
            st.markdown("---")

            # Section 2: Behavioral Responses
            st.markdown("<h2 style='text-align: center;'>Section 2: Behavioral Responses</h2>", unsafe_allow_html=True)
            st.markdown("<p style='text-align: center;'>Have you experienced the following behaviors or thought patterns lately?</p>", unsafe_allow_html=True)


            def radio_input(label, default):
                options = ["Select an option", "YES", "NO"]
                return st.radio(label, options, index=get_select_index(options, default), horizontal=True)
            
            st.markdown("---")
            q5 = radio_input("MOOD SWING:", default_values["q5"])
            st.caption("Sudden or intense shifts in mood, sometimes without an obvious cause — common in mood disorders.")
            st.markdown("---")

            q6 = radio_input("SUICIDAL THOUGHTS:", default_values["q6"])
            st.caption("Recurring thoughts of self-harm or ending your life. Seek help immediately if this applies.")
            st.markdown("---")

            q7 = radio_input("ANOREXIA:", default_values["q7"])
            st.caption("Significant restriction of food intake, fear of weight gain, or body image concerns.")
            st.markdown("---")

            q8 = radio_input("AUTHORITY RESPECT:", default_values["q8"])
            st.caption("Struggling to accept or follow directions from figures of authority (e.g., parents, managers).")
            st.markdown("---")

            q9 = radio_input("TRY-EXPLANATION:", default_values["q9"])
            st.caption("Trying to reason or explain yourself in conflicts or misunderstandings.")
            st.markdown("---")

            q10 = radio_input("AGGRESSIVE RESPONSE:", default_values["q10"])
            st.caption("Responding with anger, violence, or hostility to stress or confrontation.")
            st.markdown("---")

            q11 = radio_input("IGNORE & MOVE-ON:", default_values["q11"])
            st.caption("Tendency to suppress or walk away from issues instead of confronting them.")
            st.markdown("---")

            q12 = radio_input("NERVOUS BREAKDOWN:", default_values["q12"])
            st.caption("Feelings of emotional collapse — often after prolonged stress or anxiety.")
            st.markdown("---")

            q13 = radio_input("ADMIT MISTAKES:", default_values["q13"])
            st.caption("Ability to take accountability and acknowledge personal errors.")
            st.markdown("---")

            q14 = radio_input("OVERTHINKING:", default_values["q14"])
            st.caption("Tendency to ruminate or obsess over decisions and events.")
            st.markdown("---")

            # Section 3: Self-Evaluation
            st.markdown("<h2 style='text-align: center;'>Section 3: Rate on a scale of 1 to 9</h2>", unsafe_allow_html=True)
            st.markdown("<p style='text-align: center;'>Please rate the following aspects of your current state. Use the guide below:</p>", unsafe_allow_html=True)

            st.markdown("<p style='text-align: center;'>1-3   (Low)    – Severe difficulty or concern</p>", unsafe_allow_html=True)
            st.markdown("<p style='text-align: center;'>4-6 (Moderate) – Noticeable but manageable</p>", unsafe_allow_html=True)
            st.markdown("<p style='text-align: center;'>7-9   (High)   – Healthy, stable, or high-performing</p>", unsafe_allow_html=True)

            st.markdown("---")
            q15 = st.slider("SEXUAL ACTIVITY:", min_value=1, max_value=9, value=default_values["q15"] or 1)
            st.caption("Assesses sexual interest and satisfaction. A drop can indicate emotional or physical health issues.")
            st.markdown("---")

            q16 = st.slider("CONCENTRATION:", min_value=1, max_value=9, value=default_values["q16"] or 1)
            st.caption("Ability to stay focused and complete tasks. Low scores can relate to anxiety, ADHD, or burnout.")
            st.markdown("---")

            q17 = st.slider("OPTIMISM:", min_value=1, max_value=9, value=default_values["q17"] or 1)
            st.caption("Outlook on life and the future. Low optimism is a core marker in depression and chronic stress.")
            st.markdown("---")

            submit_button = st.form_submit_button(label="Submit")

        return {
            "submit_button": submit_button,
            "responses": {
                "q1": q1, "q2": q2, "q3": q3, "q4": q4,
                "q5": q5, "q6": q6, "q7": q7, "q8": q8,
                "q9": q9, "q10": q10, "q11": q11, "q12": q12,
                "q13": q13, "q14": q14, "q15": q15,
                "q16": q16, "q17": q17
            },
             "user_info": {
                "name": full_name,
                "age": age,
                "gender": gender,
                "contact": contact,
                "email": email,
            }
        }



    #Encoding Values

    options1_encoding = {"Usually": 3, "Sometimes": 2, "Seldom": 1, "Most-Often": 0}
    options2_encoding = {"YES": 1, "NO": 0}
    options3_encoding = {1:0, 2:1, 3:2, 4:3, 5:4, 6:5, 7:6, 8:7, 9:8}
    options4_encoding = {"Bipolar Type-1":0, "Bipolar Type-2":1, "Depression": 2,"Normal":3}
    reverse_options4_encoding = {v: k for k, v in options4_encoding.items()}

    
    # List of feature names corresponding to the questions
    feature_names = ["Sadness", "Euphoric", "Exhausted", "Sleep disorder",
                        "Mood Swing", "Suicidal thoughts", "Anorxiae", "Authority Respect", 
                        "Try-Explanation", "Aggressive Response", "Ignore & Move-On", 
                        "Nervous Break-down", "Admit Mistakes", "Overthinking", 
                        "Sexual Activity", "Concentration", "Optimism"]
    

    # Capture image using webcam
    st.write("Stay close to camera for accurate results")
    captured_image = st.camera_input("Take a picture of your face")

    if captured_image:

        # Convert to OpenCV format
        image = Image.open(captured_image)
        img_array = np.array(image)

        # Save the image
        img_path = "captured_image.jpg"
        cv2.imwrite(img_path, cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR))

        st.success(f"✅ Image saved as {img_path}")
        st.image(img_path, caption="Captured Image", use_container_width=True)

        predicted_facial_label = detect_and_predict()
        if predicted_facial_label == 0:
            st.warning("No Face Detected")
            st.stop()
        else:
            default_values = get_default_values(predicted_facial_label)

        # -------------------------------------------------------------------

        # Show the questionnaire UI
        result = user_interface(default_values)

        # Handle form submission
        if result['submit_button']:

            st.session_state.user_info = result["user_info"]

            q_values = result["responses"]
            q1, q2, q3, q4 = q_values['q1'], q_values['q2'], q_values['q3'], q_values['q4']
            q5, q6, q7, q8, q9, q10, q11 = q_values['q5'], q_values['q6'], q_values['q7'], q_values['q8'], q_values['q9'], q_values['q10'], q_values['q11']
            q12, q13, q14 = q_values['q12'], q_values['q13'], q_values['q14']
            q15, q16, q17 = q_values['q15'], q_values['q16'], q_values['q17']

            def validate_inputs(values):
                return all(value not in [None, "Select an option"] for value in values)


            all_inputs = [q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15, q16, q17]
            if not validate_inputs(all_inputs):
                st.error("Please complete all fields.")
            else:
                # Encode values
                options1_encoding = {"Usually": 3, "Sometimes": 2, "Seldom": 1, "Most-Often": 0}
                options2_encoding = {"YES": 1, "NO": 0}
                options3_encoding = {i: i-1 for i in range(1, 10)}
                options4_encoding = {"Bipolar Type-1": 0, "Bipolar Type-2": 1, "Depression": 2, "Normal": 3}
                reverse_options4_encoding = {v: k for k, v in options4_encoding.items()}

                encoded_answers = [options1_encoding[q] for q in [q1, q2, q3, q4]] + \
                                [options2_encoding[q] for q in [q5, q6, q7, q8, q9, q10, q11, q12, q13, q14]] + \
                                [options3_encoding[q] for q in [q15, q16, q17]]

                input_data = np.array(encoded_answers).reshape(1, -1)
                prediction = modelxgb.predict(input_data)
                predicted_label = reverse_options4_encoding[prediction[0]]

                # Save to Firebase (user_info + responses + predicted label)
                save_user_input_to_firebase(result["user_info"], result["responses"], predicted_label)

                shap_explanations = generate_shap_explanations(input_data, feature_names)

                # Store everything needed in session_state
                st.session_state.predicted_label = predicted_label
                st.session_state.input_data = input_data
                st.session_state.shap_explanations = shap_explanations
                st.session_state.prediction_value = prediction[0]

                # Optional: Save whether the result is "Normal" or not
                st.session_state.is_normal = predicted_label == "Normal"

                # Generate LIME explanation and store in session
                with st.spinner("Generating Your Mental Health Report.  Don't refresh this page..."):
                    st.session_state.lime_fig = lime_explaination()

                # Navigate to Report tab
                st.session_state.tab = "Mental Health Report"

                # Navigate to Report Page
                st.rerun()


elif st.session_state.tab == "Mental Health Report":


    def counterfactuals(input_data):
        import streamlit as st
        import numpy as np
        import pandas as pd

        # Simulated function to generate counterfactuals and predictions
        def simulate_counterfactuals(model, input_data, feature_names, feature_ranges, normal_class_index):
            perturbed_inputs = input_data.copy()
            results = []

            # Iterating over each feature and applying appropriate perturbation range
            for feature_index, perturb_range in enumerate(feature_ranges):
                feature_results = []
                for perturb_value in perturb_range:
                    perturbed_inputs[0, feature_index] = perturb_value
                    prediction = model.predict_proba(perturbed_inputs)
                    normal_prob = prediction[0][normal_class_index]  # Probability of being "Normal"
                    feature_results.append((feature_names[feature_index], perturb_value, normal_prob))

                results.append(feature_results)

            return results

        # List of feature names corresponding to the questions
        feature_names = ["Sadness", "Euphoric", "Exhausted", "Sleep disorder",
                        "Mood Swing", "Suicidal thoughts", "Anorxiae", "Authority Respect", 
                        "Try-Explanation", "Aggressive Response", "Ignore & Move-On", 
                        "Nervous Break-down", "Admit Mistakes", "Overthinking", 
                        "Sexual Activity", "Concentration", "Optimism"]
        
        # Encoding mappings
        options1_rev_encoding = {0: "Most-Often", 1: "Seldom", 2: "Sometimes", 3: "Usually"}
        options2_rev_encoding = {0: "NO", 1: "YES"}
        options3_rev_encoding = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7, 7: 8, 8: 9}

        # Define the perturbation ranges for each category of features
        feature_ranges = []
        
        # Apply 4 perturbation values for the first set of features
        for i in range(4):  # First four features
            feature_ranges.append(np.linspace(0, 3, 4))  # 4 values from 0 to 3

        # Apply 2 perturbation values for the second set of features
        for i in range(10):  # Next nine features
            feature_ranges.append(np.linspace(0, 1, 2))  # 2 values (0, 1)

        # Apply 9 perturbation values for the third set of features
        for i in range(3):  # Last three features
            feature_ranges.append(np.linspace(0, 8, 9))  # 9 values from 0 to 8

        normal_class_index = 3  # Assuming 'Normal' class is at index 3 in your model's predictions

        # Assuming you have a trained model 'modelxgb'
        results = simulate_counterfactuals(modelxgb, input_data, feature_names, feature_ranges, normal_class_index)

        st.title("Counterfactual Suggestions to Achieve Normal Prediction")

        # Create a list to hold the rows for the table
        table_data = []

        for feature_results in results:
            feature_name = feature_results[0][0]

            # Find the perturbation that gives the highest probability of being "Normal"
            best_perturbation = max(feature_results, key=lambda x: x[2])

            # Safeguard check for perturbation values before accessing encodings
            perturb_value = int(best_perturbation[1])

            # Get the appropriate value for the feature from the encodings
            if feature_name in ["Sadness", "Euphoric", "Exhausted", "Sleep disorder"]:
                if perturb_value in options1_rev_encoding:
                    suggested_value = options1_rev_encoding[perturb_value]
                else:
                    st.error(f"Unexpected perturbation value {perturb_value} for {feature_name}.")
                    continue
            elif feature_name in ["Mood Swing", "Suicidal thoughts", "Anorxiae", "Authority Respect", 
                                "Try-Explanation", "Aggressive Response", "Ignore & Move-On", 
                                "Nervous Break-down", "Admit Mistakes", "Overthinking"]:
                if perturb_value in options2_rev_encoding:
                    suggested_value = options2_rev_encoding[perturb_value]
                else:
                    st.error(f"Unexpected perturbation value {perturb_value} for {feature_name}.")
                    continue
            else:  # For sliders (Sexual Activity, Concentration, Optimism)
                if perturb_value in options3_rev_encoding:
                    suggested_value = options3_rev_encoding[perturb_value]
                else:
                    st.error(f"Unexpected perturbation value {perturb_value} for {feature_name}.")
                    continue

            # Add the suggestion to the table data
            table_data.append({
                "Feature": feature_name,
                "Change value to": suggested_value,
                "Increment in probability of being Normal": f"{best_perturbation[2]:.2f}"
            })

        # Create a DataFrame for the table
        df = pd.DataFrame(table_data)

        # Display the table in Streamlit
        st.table(df)

    st.markdown(
    "<h1 style='text-align: center;'>📊 Mental Health Report</h1>",
    unsafe_allow_html=True
)
    if "predicted_label" in st.session_state:
        predicted_label = st.session_state.predicted_label
        input_data = st.session_state.input_data
        shap_explanations = st.session_state.shap_explanations
        prediction = st.session_state.prediction_value
        lime_fig = st.session_state.lime_fig
        is_normal = st.session_state.is_normal
        user_info = st.session_state.get("user_info", {})

        # --- User Info Section ---
        st.markdown("### 👤 User Information")
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**Name:** {user_info.get('name', 'N/A')}")
            st.write(f"**Age:** {user_info.get('age', 'N/A')}")
            st.write(f"**Gender:** {user_info.get('gender', 'N/A')}")
        with col2:
            st.write(f"**Contact:** {user_info.get('contact', 'N/A')}")
            st.write(f"**Email:** {user_info.get('email', 'N/A')}")
            st.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}")

        # --- Prediction Result ---
        st.markdown(f"### 🧠 Prediction Result: **{predicted_label}**")
        st.markdown(f"**Status:** {'✅ Normal' if is_normal else '⚠️ Needs Attention'}")

        # SHAP Explanation
        if not is_normal:
            st.subheader(f"Symptoms Contributing to {predicted_label}")
            fig_shap, ax = plt.subplots()
            shap.waterfall_plot(shap_explanations[prediction], show=False)
            st.pyplot(fig_shap)
            st.write("You are not well, check the counterfactuals below for personalized suggestions")
            counterfactuals(input_data)
        else:
            st.subheader("Symptoms Contributing to Normal")
            fig_shap, ax = plt.subplots()
            shap.waterfall_plot(shap_explanations[3], show=False)
            st.pyplot(fig_shap)
            st.write("You are well, keep it up!")

        # LIME Explanation
        st.subheader(f"Facial Features Analysis")
        st.pyplot(fig=lime_fig)

        # Save SHAP plot
        shap_fig, ax = plt.subplots()
        shap.waterfall_plot(shap_explanations[prediction], show=False)
        shap_path = "shap_contribution.png"
        shap_fig.savefig(shap_path, bbox_inches="tight")

        # Save LIME plot
        lime_path = "lime_analysis.png"
        lime_fig.savefig(lime_path, bbox_inches="tight")

        # Create downloadable report
        st.markdown("### 📥 Download Your Report")
        if st.button("📥 Download Report as PDF"):
            # Example: get name from earlier form (you can adjust if needed)
            user_info = st.session_state.get("user_info", {})

            pdf_path = generate_pdf_report(
                user_info=user_info,
                predicted_label=predicted_label,
                is_normal=is_normal,
                shap_path=shap_path,
                lime_path=lime_path
            )


            with open(pdf_path, "rb") as f:
                st.download_button(
                    label="📄 Click here to download your PDF report",
                    data=f,
                    file_name="mental_health_report.pdf",
                    mime="application/pdf"
                )

    else:
        st.warning("⚠️ No report available. Please complete the prediction form first.")

    
# Define a session state key for form fields
if 'name' not in st.session_state:
    st.session_state.name = ""
    st.session_state.age = 0
    st.session_state.gender = "Male"
    st.session_state.contact = ""
    st.session_state.email = ""
    st.session_state.preferred_date = None
    st.session_state.preferred_time = None
    st.session_state.symptoms = ""


elif st.session_state.tab == "Book Appointment":
    st.markdown(
    "<h1 style='text-align: center;'>📅 Book Appointment</h1>",
    unsafe_allow_html=True
)

    with st.form("appointment_form"):
        name = st.text_input("Full Name")
        age = st.number_input("Age", min_value=0, max_value=120, step=1)
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        contact = st.text_input("Contact Number")
        email = st.text_input("Email Address")
        preferred_date = st.date_input("Preferred Appointment Date")
        preferred_time = st.time_input("Preferred Time")
        symptoms = st.text_area("Briefly describe your symptoms or concerns")

        submitted = st.form_submit_button("Book Appointment")

        if submitted:
            errors = []

            # Validation
            if not name.strip():
                errors.append("Full Name is required.")
            if not contact.strip() or not contact.isdigit() or len(contact) != 10:
                errors.append("Contact Number must be exactly 10 digits.")
            if not email.strip() or "@" not in email or "." not in email:
                errors.append("Enter a valid email address.")
            if not symptoms.strip():
                errors.append("Please describe your symptoms or concerns.")

            if errors:
                for error in errors:
                    st.warning(error)
            else:
                # Prepare data dictionary
                appointment_data = {
                    "name": name,
                    "age": age,
                    "gender": gender,
                    "contact": contact,
                    "email": email,
                    "preferred_date": str(preferred_date),
                    "preferred_time": str(preferred_time),
                    "symptoms": symptoms,
                }

                # Save to MongoDB
                inserted_id = save_appointment(appointment_data)

                st.success(f"✅ Appointment booked for {name} Successfully 🥳.")
                st.info(f"You will contacted by the consultant at your selected Time Slot : {preferred_time} on Date : {preferred_date}.")

elif st.session_state.tab == "Mental Health Sessions":
    st.markdown(
    """
    <h1 style='text-align: center;'>🧘‍♀️ Health Maintenance Sessions</h1>
    <p style='text-align: center;'>These curated sessions help you maintain mental and physical wellness.</p>
    """,
    unsafe_allow_html=True
)


    # --- Yoga Section ---
    st.header("🧘 Yoga for Relaxation")
    yoga_videos = [
        "https://www.youtube.com/watch?v=v7AYKMP6rOE",
        "https://www.youtube.com/watch?v=4pLUleLdwY4",
        "https://youtu.be/GLy2rYHwUqY?si=9ajPgz8TdrvAQRBO",
        "https://www.youtube.com/watch?v=--jhKVdZOJM",
        "https://www.youtube.com/watch?v=OQ6NfFIr2jw",
        "https://youtu.be/s2NQhpFGIOg?si=1RopAlbSWiOxdbR1"
    ]

    for i in range(0, len(yoga_videos), 3):
        cols = st.columns(3)
        for j in range(3):
            if i + j < len(yoga_videos):
                cols[j].video(yoga_videos[i + j])

    # --- Mental Health Exercises Section ---
    st.header("🧠 Mental Health Exercises")
    mental_videos = [
        "https://www.youtube.com/watch?v=ZToicYcHIOU",
        "https://www.youtube.com/watch?v=inpok4MKVLM",
        "https://www.youtube.com/watch?v=MIr3RsUWrdo",
        "https://youtu.be/sfSDQRdIvTc?si=sqGhgjmh2FHKob4J",
        "https://youtu.be/7CBfCW67xT8?si=q5h6GlSBJQ7VcMlN",
        "https://www.youtube.com/watch?v=6p_yaNFSYao"
    ]

    for i in range(0, len(mental_videos), 3):
        cols = st.columns(3)
        for j in range(3):
            if i + j < len(mental_videos):
                cols[j].video(mental_videos[i + j])

