import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

BASE = Path(__file__).parent

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="wide")

NUMERIC = [
    "Age", "mother_education", "father_education", "travel_time", "study_time",
    "previous_failures", "family_relationship", "free_time", "social_outing",
    "worked_alcohol_consumption", "weekend_alcohol_consumption", "health_status",
    "absences", "first_period_grade", "second_period_grade",
]

EDU = {0: "0 - None", 1: "1 - Primary (4th grade)", 2: "2 - 5th to 9th grade",
       3: "3 - Secondary", 4: "4 - Higher education"}
JOBS = ["at_home", "health", "other", "services", "teacher"]


@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE / "student_performance_model.pkl")
    scaler = joblib.load(BASE / "feature_scaler.pkl")
    return model, scaler


def build_features(inputs, model, scaler):
    """Rebuild the exact 41-column layout used in training (get_dummies, drop_first=True)."""
    cols = list(model.feature_names_in_)
    row = pd.DataFrame(0.0, index=[0], columns=cols)
    for key, val in inputs.items():
        if key in NUMERIC:
            row.at[0, key] = float(val)
        else:
            dummy = f"{key}_{val}"
            if dummy in row.columns:  # the dropped (reference) category stays all-zero
                row.at[0, dummy] = 1.0
    num_cols = list(scaler.feature_names_in_)
    row[num_cols] = scaler.transform(row[num_cols])
    return row


def grade_band(g):
    if g >= 16:
        return "Excellent", "🟢"
    if g >= 13:
        return "Good", "🟢"
    if g >= 10:
        return "Pass", "🟡"
    return "At risk (Fail)", "🔴"


st.title("🎓 Student Performance Predictor")
st.caption("Predicts a student's final grade (G3, scale 0-20) using a tuned Random Forest "
           "trained on the UCI Student Performance dataset.")

try:
    model, scaler = load_artifacts()
except FileNotFoundError:
    st.error("Could not find `student_performance_model.pkl` / `feature_scaler.pkl`. "
             "Put them in the same folder as app.py.")
    st.stop()

tab_predict, tab_about = st.tabs(["🔮 Predict", "📊 About the model"])

with tab_predict:
    with st.form("student_form"):
        st.subheader("Academic record")
        c1, c2, c3, c4 = st.columns(4)
        g1 = c1.slider("First period grade (G1)", 0, 20, 10)
        g2 = c2.slider("Second period grade (G2)", 0, 20, 10)
        absences = c3.number_input("Absences", 0, 100, 4)
        failures = c4.selectbox("Previous failures", [0, 1, 2, 3])

        c1, c2, c3, c4 = st.columns(4)
        study_time = c1.selectbox(
            "Weekly study time", [1, 2, 3, 4],
            format_func=lambda x: {1: "< 2 hours", 2: "2-5 hours", 3: "5-10 hours", 4: "> 10 hours"}[x], index=1)
        school = c2.selectbox("School", ["GP", "MS"])
        reason = c3.selectbox("Reason for choosing school", ["course", "home", "reputation", "other"])
        higher = c4.selectbox("Wants higher education", ["yes", "no"])

        st.subheader("Support")
        c1, c2, c3, c4 = st.columns(4)
        schoolsup = c1.selectbox("Extra school support", ["no", "yes"])
        famsup = c2.selectbox("Family support", ["yes", "no"])
        paid = c3.selectbox("Paid extra classes", ["no", "yes"])
        activities = c4.selectbox("Extracurricular activities", ["no", "yes"])

        st.subheader("Personal")
        c1, c2, c3, c4 = st.columns(4)
        gender = c1.selectbox("Gender", ["F", "M"])
        age = c2.slider("Age", 15, 22, 17)
        address = c3.selectbox("Address", ["U", "R"], format_func=lambda x: "Urban" if x == "U" else "Rural")
        relationship = c4.selectbox("In a relationship", ["no", "yes"])

        c1, c2, c3, c4 = st.columns(4)
        nursery = c1.selectbox("Attended nursery", ["yes", "no"])
        internet = c2.selectbox("Internet at home", ["yes", "no"])
        travel = c3.selectbox(
            "Travel time to school", [1, 2, 3, 4],
            format_func=lambda x: {1: "< 15 min", 2: "15-30 min", 3: "30-60 min", 4: "> 1 hour"}[x])
        health = c4.slider("Health status (1 bad - 5 good)", 1, 5, 3)

        st.subheader("Lifestyle")
        c1, c2, c3, c4, c5 = st.columns(5)
        free_time = c1.slider("Free time", 1, 5, 3)
        goout = c2.slider("Going out", 1, 5, 3)
        dalc = c3.slider("Weekday alcohol", 1, 5, 1)
        walc = c4.slider("Weekend alcohol", 1, 5, 2)
        famrel = c5.slider("Family relationship", 1, 5, 4)

        st.subheader("Family background")
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        medu = c1.selectbox("Mother's education", list(EDU), format_func=EDU.get, index=3)
        fedu = c2.selectbox("Father's education", list(EDU), format_func=EDU.get, index=2)
        mjob = c3.selectbox("Mother's job", JOBS, index=2)
        fjob = c4.selectbox("Father's job", JOBS, index=2)
        guardian = c5.selectbox("Guardian", ["mother", "father", "other"])
        famsize = c6.selectbox("Family size", ["GT3", "LE3"],
                               format_func=lambda x: "> 3 members" if x == "GT3" else "<= 3 members")
        pstatus = st.selectbox("Parents' status", ["T", "A"],
                               format_func=lambda x: "Living together" if x == "T" else "Apart")

        submitted = st.form_submit_button("Predict final grade", type="primary", use_container_width=True)

    if submitted:
        inputs = {
            "school_name": school, "Gender": gender, "Age": age, "Address": address,
            "family_size": famsize, "parent_status": pstatus,
            "mother_education": medu, "father_education": fedu,
            "mother_job": mjob, "father_job": fjob,
            "school_choice_reason": reason, "guardian": guardian,
            "travel_time": travel, "study_time": study_time, "previous_failures": failures,
            "school_support": schoolsup, "family_support": famsup, "paid_classes": paid,
            "extracurricular_activity": activities, "nursery_attendence": nursery,
            "higher_education": higher, "internett_access": internet, "relationship": relationship,
            "family_relationship": famrel, "free_time": free_time, "social_outing": goout,
            "worked_alcohol_consumption": dalc, "weekend_alcohol_consumption": walc,
            "health_status": health, "absences": absences,
            "first_period_grade": g1, "second_period_grade": g2,
        }
        X = build_features(inputs, model, scaler)
        pred = float(max(0, min(20, model.predict(X)[0])))
        label, icon = grade_band(pred)

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted final grade (G3)", f"{pred:.1f} / 20")
        m2.metric("Performance band", f"{icon} {label}")
        m3.metric("Change vs. G2", f"{pred - g2:+.1f}")
        st.progress(pred / 20)
        if pred < 10:
            st.warning("This student is predicted to fail (< 10). Consider early support, "
                       "e.g. tutoring or reducing absences.")
        else:
            st.success("This student is predicted to pass.")

with tab_about:
    st.subheader("Model summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("R² score", "0.813")
    c2.metric("MAE", "1.18")
    c3.metric("RMSE", "1.96")
    st.write(
        "- **Algorithm:** Random Forest Regressor (tuned with RandomizedSearchCV, 5-fold CV)\n"
        "- **Data:** UCI Student Performance (395 students, 33 features)\n"
        "- **Preprocessing:** one-hot encoding, StandardScaler on numeric columns, 80/20 split\n"
        "- **Target:** `final_grade` (G3), scale 0-20; 10 or above is a pass"
    )
    st.subheader("Top 10 important features")
    imp = pd.Series(model.feature_importances_, index=model.feature_names_in_).nlargest(10)
    st.bar_chart(imp.sort_values())
    st.caption("G1 and G2 dominate the prediction, which is expected: past grades are the "
               "strongest signal of the final grade.")
