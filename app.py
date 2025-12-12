# app.py
import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# -----------------------------------------
# PAGE CONFIG
# -----------------------------------------
st.set_page_config(
    page_title="Student Performance Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🎓 Student Performance Analytics Dashboard")
st.markdown("A complete data-cleaning, visualization, and prediction dashboard using Streamlit.")

# -----------------------------------------
# LOAD DATA
# -----------------------------------------
DATA_FILE = "Students_Grading_Dataset.csv.csv"

try:
    df = pd.read_csv(DATA_FILE)
except FileNotFoundError:
    st.error(f"❌ File not found: {DATA_FILE}")
    st.stop()

# Keep a raw copy for display if needed later
raw_df = df.copy()

# -----------------------------------------
# FULL DATA CLEANING
# -----------------------------------------

# Standardize Department values
df['Department'] = df['Department'].astype(str).str.strip().str.title().replace({
    "Cs": "Computer Science",
    "C.S": "Computer Science",
    "Computer Sci": "Computer Science",
    "Biz": "Business",
    "Eng": "Engineering",
    "Engineer": "Engineering"
})

# Standardize Gender values
df['Gender'] = df['Gender'].astype(str).str.strip().str.title().replace({
    "M": "Male",
    "F": "Female"
})

# Identify numeric and categorical columns
num_cols = df.select_dtypes(include=['number']).columns
cat_cols = df.select_dtypes(include=['object']).columns

# Attendance per-department median
df['Attendance (%)'] = df.groupby('Department')['Attendance (%)'].transform(
    lambda x: x.fillna(x.median())
)

# Fill numeric with median
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# Fill categorical with mode
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Winsorization (cap outliers at 5th and 95th percentile)
for col in num_cols:
    q1 = df[col].quantile(0.05)
    q2 = df[col].quantile(0.95)
    df[col] = df[col].clip(q1, q2)

# Fix invalid numeric values (0–100)
for col in num_cols:
    df[col] = df[col].clip(lower=0, upper=100)

# Recalculate grade based on Total_Score
def assign_grade(score):
    if score >= 90:
        return "A"
    elif score >= 80:
        return "B"
    elif score >= 70:
        return "C"
    elif score >= 60:
        return "D"
    else:
        return "F"

df['Grade'] = df['Total_Score'].apply(assign_grade)

# -----------------------------------------
# SIDEBAR FILTERS
# -----------------------------------------
st.sidebar.header("🔍 Filters")

dept_options = ["All"] + sorted(df["Department"].unique().tolist())
gender_options = ["All"] + sorted(df["Gender"].unique().tolist())

department_filter = st.sidebar.selectbox("Select Department", dept_options)
gender_filter = st.sidebar.selectbox("Select Gender", gender_options)

filtered_df = df.copy()
if department_filter != "All":
    filtered_df = filtered_df[filtered_df["Department"] == department_filter]
if gender_filter != "All":
    filtered_df = filtered_df[filtered_df["Gender"] == gender_filter]

# -----------------------------------------
# DATA PREVIEW
# -----------------------------------------
st.subheader("📊 Full Cleaned Dataset")

with st.expander("Click to View All 540 Rows"):
    st.dataframe(df, height=600, use_container_width=True)

st.write(f"Total Rows Loaded: {len(df)} (All preserved)")

# -----------------------------------------
# VISUALIZATIONS
# -----------------------------------------
st.subheader("📈 Visualizations")

col1, col2 = st.columns(2)

# -------------------------
# BAR CHART: Average Total Score by Department
# -------------------------
with col1:
    dept_scores = df.groupby("Department", as_index=False)["Total_Score"].mean()

    st.markdown("### 📊 BAR CHART — Average Total Score by Department")
    fig1 = px.bar(
        dept_scores,
        x="Department",
        y="Total_Score",
        title="Average Total Score by Department",
        color="Department"
    )
    st.plotly_chart(fig1, use_container_width=True)

# -------------------------
# SCATTER PLOT: Midterm vs Final Score
# -------------------------
with col2:
    st.markdown("### 🔵 SCATTER PLOT — Midterm vs Final Score")
    fig2 = px.scatter(
        filtered_df,
        x="Midterm_Score",
        y="Final_Score",
        color="Department",
        title="Midterm vs Final Score"
    )
    st.plotly_chart(fig2, use_container_width=True)

# -------------------------
# HEATMAP: Correlation Matrix
# -------------------------
st.markdown("### 🔥 HEATMAP — Correlation Matrix of Numeric Variables")
num_df = df.select_dtypes(include=['number'])
fig3 = px.imshow(
    num_df.corr(),
    color_continuous_scale="RdBu",
    title="Correlation Matrix"
)
st.plotly_chart(fig3, use_container_width=True)

# -------------------------
# BOX PLOT: Total Score Distribution Across Departments
# -------------------------
st.markdown("### 📦 BOX PLOT — Total Score Distribution by Department")
fig4 = px.box(
    df,
    y="Total_Score",
    color="Department",
    title="Total Score Distribution Across Departments"
)
st.plotly_chart(fig4, use_container_width=True)

# -------------------------
# PIE CHART: Gender Distribution
# -------------------------
st.markdown("### 🥧 PIE CHART — Gender Distribution")
fig5 = px.pie(
    df,
    names="Gender",
    hole=0.3,
    title="Gender Breakdown"
)
st.plotly_chart(fig5, use_container_width=True)

# -----------------------------------------
# ADVANCED MACHINE LEARNING MODEL
# -----------------------------------------
st.subheader("🤖 Advanced Final Score Prediction Model")

# Features and target
X = df[['Midterm_Score', 'Assignments_Avg', 'Attendance (%)']]
y = df['Final_Score']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Random Forest model
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=10,
    random_state=42
)
model.fit(X_train, y_train)

# Predictions
pred = model.predict(X_test)

# Model accuracy metrics
r2 = r2_score(y_test, pred)
mae = mean_absolute_error(y_test, pred)

st.write(f"**Model R² Score:** {r2:.3f}")
st.write(f"**Mean Absolute Error:** {mae:.2f} points")

# -------------------------
# REGRESSION SCATTER PLOT: Actual vs Predicted
# -------------------------
st.markdown("### 📉 REGRESSION SCATTER PLOT — Actual vs Predicted Final Scores")
fig6 = px.scatter(
    x=y_test,
    y=pred,
    labels={'x': 'Actual Final Score', 'y': 'Predicted Final Score'},
    title="Actual vs Predicted Final Scores (Random Forest)"
)
st.plotly_chart(fig6, use_container_width=True)

# -------------------------
# BAR CHART: Feature Importance
# -------------------------
importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values(by='Importance', ascending=False)

st.markdown("### ⭐ BAR CHART — Feature Importance Ranking")
fig_imp = px.bar(
    importance,
    x='Feature',
    y='Importance',
    title="Feature Importance"
)
st.plotly_chart(fig_imp, use_container_width=True)

# -----------------------------------------
# PREDICTION INTERFACE
# -----------------------------------------
st.subheader("🎯 Predict a Student's Final Score")

colA, colB, colC = st.columns(3)
midterm = colA.number_input("Midterm Score", 0, 100, 75)
assignments = colB.number_input("Assignments Avg", 0, 100, 80)
attendance = colC.number_input("Attendance (%)", 0, 100, 90)

if st.button("Predict"):
    result = model.predict([[midterm, assignments, attendance]])[0]
    st.success(f"Predicted Final Score: **{result:.2f}**")
