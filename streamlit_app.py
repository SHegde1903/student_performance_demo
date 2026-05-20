import streamlit as st
import pandas as pd
import os, joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import subprocess, sys

# ==============================================
# 🎨 Streamlit Page Configuration + Theme
# ==============================================
st.set_page_config(page_title="🎓 EduPredict - Student Performance Analysis", layout="wide")

st.markdown("""
    <style>
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(135deg, #EAF2F8 0%, #EBF5FB 100%);
        }
        [data-testid="stSidebar"] {
            background: #FDFEFE;
        }
        h1, h2, h3 {
            color: #1A5276;
        }
        .metric-card {
            background-color: white;
            border-radius: 15px;
            padding: 20px;
            box-shadow: 0px 2px 10px rgba(0,0,0,0.1);
            margin-bottom: 15px;
        }
    </style>
""", unsafe_allow_html=True)

# ==============================================
# 📁 File Paths
# ==============================================
BASE_DIR = os.path.dirname(__file__)
model_dir = os.path.join(BASE_DIR, "models")
clf_path = os.path.join(model_dir, "pass_clf.pkl")
reg_path = os.path.join(model_dir, "score_reg.pkl")
data_students_path = os.path.join(BASE_DIR, "data_students.csv")
data_perf_path = os.path.join(BASE_DIR, "data_performance.csv")

# ==============================================
# 🧭 Sidebar Navigation
# ==============================================
st.sidebar.title("🎓 EduPredict")
st.sidebar.subheader("Student Performance Analysis")

page = st.sidebar.radio("Go to:", [
    "🏠 Home",
    "📊 Visualizations",
    "🤖 Predict Student Outcome",
    "📤 Upload & Retrain",
    "ℹ️ About"
])

# ==============================================
# 🏠 HOME PAGE
# ==============================================
if page == "🏠 Home":
    st.markdown("<h1 style='text-align:center;'>🎓 EduPredict: Student Performance Analysis</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center;'>Analyze, predict, and visualize student outcomes using data-driven insights</p>", unsafe_allow_html=True)
    st.markdown("---")

    # ✅ Check if performance data exists
    if os.path.exists(data_perf_path):
        perf = pd.read_csv(data_perf_path)

        # ✅ Check if student details exist
        if os.path.exists(data_students_path):
            students = pd.read_csv(data_students_path)

            # Normalize column names
            perf.columns = perf.columns.str.strip().str.lower()
            students.columns = students.columns.str.strip().str.lower()

            # Map common variations
            rename_map = {}
            for col in students.columns:
                if col in ["studentid", "student_id"]:
                    rename_map[col] = "student_id"
                elif col in ["student name", "name"]:
                    rename_map[col] = "name"
                elif col in ["dept", "department"]:
                    rename_map[col] = "department"
                elif col in ["age"]:
                    rename_map[col] = "age"
            students.rename(columns=rename_map, inplace=True)

            # ✅ Check for missing required columns
            required_cols = ["student_id", "name", "department", "age"]
            missing_cols = [c for c in required_cols if c not in students.columns]
            if missing_cols:
                st.error(f"❌ Missing required columns in student details: {missing_cols}")
                st.stop()

            # Ensure student_id is string and stripped
            perf["student_id"] = perf["student_id"].astype(str).str.strip()
            students["student_id"] = students["student_id"].astype(str).str.strip()

            # Merge datasets
            data = pd.merge(
                perf,
                students[["student_id", "name", "department", "age"]],
                on="student_id",
                how="left"
            )

            # Fill missing student info safely
            for col in ["name", "department", "age"]:
                if col in data.columns:
                    data[col].fillna("Not Found", inplace=True)

        else:
            st.error("⚠️ Student details file not found. Please upload 'data_students.csv'.")
            st.stop()

        # ==============================================
        # 🧮 Dashboard Summary
        # ==============================================
        st.subheader("📘 Overview")
        col1, col2, col3 = st.columns(3)
        col1.metric("👨‍🎓 Total Students", len(data))
        col2.metric("📅 Avg Attendance %", round(data["attendance_percent"].mean(), 2))
        col3.metric("🧮 Avg Final Score", round(data["final"].mean(), 2))

        # ==============================================
        # 🧾 Display Table
        # ==============================================
        st.markdown("---")
        st.markdown("### 👩‍💻 Complete Student Details")
        st.write("Below is the detailed list of all students with academic and behavioral data:")

        display_cols = [
            "student_id", "name", "department", "age",
            "exam1", "exam2", "final",
            "attendance_percent", "avg_assignment_score", "lms_activity_count"
        ]

        # Only include columns that exist in the merged data
        display_cols = [c for c in display_cols if c in data.columns]

        st.dataframe(data[display_cols], use_container_width=True)

        # ==============================================
        # 💾 Download merged CSV
        # ==============================================
        csv = data[display_cols].to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Student Details (CSV)",
            data=csv,
            file_name="student_details_full.csv",
            mime="text/csv"
        )

    else:
        st.error("❌ Performance dataset not found. Please upload or retrain the system.")

# ==============================================
# 📊 VISUALIZATION PAGE
# ==============================================
elif page == "📊 Visualizations":
    st.header("📈 Student Performance Trends")

    if os.path.exists(data_perf_path):
        perf = pd.read_csv(data_perf_path)

        st.subheader("Attendance vs Final Score Scatter Plot")
        st.scatter_chart(perf, x="attendance_percent", y="final")

        st.subheader("Assignment Score vs Final Score")
        st.line_chart(perf[["avg_assignment_score", "final"]])

        st.subheader("Summary Statistics")
        st.dataframe(perf.describe().T, use_container_width=True)
    else:
        st.error("No performance data found. Please upload dataset first.")

# ==============================================
# 🤖 PREDICT STUDENT OUTCOME PAGE
# ==============================================
elif page == "🤖 Predict Student Outcome":
    st.header("🎯 Predict Student Performance")

    if os.path.exists(clf_path) and os.path.exists(reg_path):
        clf = joblib.load(clf_path)
        reg = joblib.load(reg_path)

        # ✅ Load main dataset (includes name, dept, age)
        if os.path.exists(data_perf_path):
            data = pd.read_csv(data_perf_path)
        else:
            st.error("No dataset found!")
            st.stop()

        # ✅ Ensure essential columns exist
        for col in ["student_id", "name", "department", "age"]:
            if col not in data.columns:
                data[col] = "Unknown"

        # ✅ Dropdown list
        options = data.apply(lambda r: f"{r['student_id']} - {r['name']}", axis=1)
        sel = st.selectbox("Select Student", options)
        student_id = sel.split(" - ")[0]

        # ✅ Fetch selected student’s row
        row = data.loc[data["student_id"] == student_id].iloc[0]

        # ================================
        # 🧍 Student Info Section
        # ================================
        st.markdown("### 👨‍🎓 Student Profile")

        info_col1, info_col2, info_col3 = st.columns(3)
        with info_col1:
            st.metric("🆔 Student ID", row["student_id"])
            st.metric("👩‍🎓 Name", row["name"])
        with info_col2:
            st.metric("🏫 Department", row["department"])
            st.metric("🎂 Age", str(row["age"]))
        with info_col3:
            st.metric("📅 Attendance (%)", row["attendance_percent"])
            st.metric("📘 Avg Assignment Score", row["avg_assignment_score"])

        st.markdown("---")
        st.subheader("📊 Academic Performance")

        col1, col2, col3 = st.columns(3)
        col1.metric("🧮 Exam 1", row["exam1"])
        col2.metric("🧮 Exam 2", row["exam2"])
        col3.metric("🎯 Final Exam", row["final"])

        st.markdown("---")

        # ================================
        # 🔍 Prediction Section
        # ================================
        st.subheader("🤖 AI Prediction Results")

        features = ["attendance_percent", "avg_assignment_score", "lms_activity_count", "exam1", "exam2"]
        X_student = row[features].values.reshape(1, -1)

        proba = clf.predict_proba(X_student)[0]
        pass_prob = proba[1] if len(proba) > 1 else (proba[0] if clf.classes_[0] == 1 else 1 - proba[0])
        score_pred = reg.predict(X_student)[0]

        pred_col1, pred_col2 = st.columns(2)
        pred_col1.metric("✅ Probability of Passing", f"{pass_prob*100:.1f}%")
        pred_col2.metric("📘 Predicted Final Score", f"{score_pred:.1f}")

        if pass_prob < 0.6:
            st.error("🚨 Early Warning: This student is at risk of failing. Please consider extra mentoring.")
        else:
            st.success("🌟 Student is likely to pass successfully! Great job!")
    else:
        st.warning("Please train or upload models first using the 'Upload & Retrain' page.")

# ==============================================
# 📤 UPLOAD & RETRAIN PAGE
# ==============================================
elif page == "📤 Upload & Retrain":
    st.header("📤 Upload Dataset & Auto-Retrain Models")

    uploaded = st.file_uploader(
        "Upload CSV with columns: student_id,name,department,age,exam1,exam2,final,attendance_percent,avg_assignment_score,lms_activity_count",
        type=["csv"]
    )

    if uploaded is not None:
        try:
            new_data = pd.read_csv(uploaded)
            st.write("✅ Uploaded dataset preview:")
            st.dataframe(new_data.head())

            required_cols = [
                "student_id", "name", "department", "age",
                "exam1", "exam2", "final",
                "attendance_percent", "avg_assignment_score", "lms_activity_count"
            ]

            if all(col in new_data.columns for col in required_cols):
                st.success("All required columns found! Ready for retraining.")
                if st.button("🔄 Retrain Models Now"):
                    new_data.to_csv(data_perf_path, index=False)
                    st.info("Retraining models... please wait.")
                    progress = st.progress(10)
                    result = subprocess.run([sys.executable, os.path.join(BASE_DIR, "train_model.py")],
                                            capture_output=True, text=True)
                    progress.progress(100)
                    if result.returncode == 0:
                        st.success("✅ Models retrained successfully!")
                        st.balloons()
                    else:
                        st.error("❌ Error retraining models. Check logs below:")
                        st.code(result.stderr)
            else:
                st.error("Uploaded CSV missing one or more required columns.")
        except Exception as e:
            st.error(f"Error reading uploaded file: {e}")

# ==============================================
# ℹ️ ABOUT PAGE
# ==============================================
elif page == "ℹ️ About":
    st.header("ℹ️ About EduPredict")
    st.write("""
    **EduPredict: Student Performance Analysis**  
    A Python + Streamlit based system to help educational institutions monitor, analyze, and predict student outcomes.

    **Features:**
    - Predict students' pass/fail probability  
    - Visualize attendance, exam, and LMS data  
    - Retrain ML models instantly  
    - Interactive dashboard interface  

    **Tech Stack:**
    - Python 🐍  
    - Streamlit (UI)  
    - scikit-learn (ML)  
    - pandas, numpy (Data Analysis)  

    **Developed by:** Shashipriya Hegde 💡
    """)
