
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import requests
import os
from pathlib import Path

# ------------------------------------------------------------
# 1. PAGE CONFIGURATION
# ------------------------------------------------------------

st.set_page_config(
    page_title="WorkPulse AI | Employee Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_PATH = Path(__file__).resolve().parent

DATA_PATH = PROJECT_PATH / "data"
MODEL_PATH = PROJECT_PATH / "models"

DATA_PATH.mkdir(parents=True, exist_ok=True)
MODEL_PATH.mkdir(parents=True, exist_ok=True)


def find_project_file(filename, folder, fallback_to_root=True):
    candidates = [folder / filename]

    if fallback_to_root:
        candidates.append(PROJECT_PATH / filename)

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    return candidates[0]


LIVE_DATA = DATA_PATH / "live_employee_records.csv"

SAMPLE_DATA = find_project_file(
    "employee_productivity_dataset.csv",
    DATA_PATH
)

# ------------------------------------------------------------
# 2. CUSTOM PROFESSIONAL CSS
# ------------------------------------------------------------

st.markdown("""
<style>
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"] {
        background-color: #F4F7FB !important;
        color: #243449 !important;
    }

    [data-testid="stMain"] p,
    [data-testid="stMain"] span,
    [data-testid="stMain"] label,
    [data-testid="stMain"] li,
    [data-testid="stMain"] [data-testid="stMarkdownContainer"],
    [data-testid="stMain"] [data-testid="stWidgetLabel"],
    [data-testid="stMain"] [data-testid="stWidgetLabel"] p {
        color: #243449 !important;
        opacity: 1 !important;
    }

    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3,
    [data-testid="stMain"] h4,
    [data-testid="stMain"] h5,
    [data-testid="stMain"] h6,
    .main-title,
    .section-title {
        color: #14243A !important;
        opacity: 1 !important;
    }

    .main-title {
        font-size: 30px;
        font-weight: 800;
    }

    .subtitle {
        color: #52657A !important;
        font-size: 14px;
        opacity: 1 !important;
    }

    [data-testid="stSidebar"] {
        background-color: #14243A !important;
    }

    [data-testid="stSidebar"] * {
        color: #FFFFFF !important;
        opacity: 1 !important;
    }

    [data-testid="stMain"] input,
    [data-testid="stMain"] textarea {
        background-color: #FFFFFF !important;
        color: #243449 !important;
        -webkit-text-fill-color: #243449 !important;
        border-color: #CBD5E1 !important;
        opacity: 1 !important;
    }

    [data-testid="stMain"] input::placeholder,
    [data-testid="stMain"] textarea::placeholder {
        color: #718096 !important;
        -webkit-text-fill-color: #718096 !important;
        opacity: 1 !important;
    }

    [data-testid="stMain"] [data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        color: #243449 !important;
        border-color: #CBD5E1 !important;
    }

    [data-testid="stMain"] [data-baseweb="select"] *,
    [data-testid="stMain"] [role="option"] {
        color: #243449 !important;
        -webkit-text-fill-color: #243449 !important;
    }

    [data-testid="stMain"] [role="listbox"] {
        background-color: #FFFFFF !important;
    }

    [data-testid="stMain"] [data-testid="stSlider"] *,
    [data-testid="stMain"] [data-testid="stNumberInput"] button {
        opacity: 1 !important;
    }

    div.stButton > button,
    div.stFormSubmitButton > button {
        border-radius: 8px;
        font-weight: 600;
    }

    [data-testid="stMetric"] {
        background: #FFFFFF;
        padding: 14px;
        border-radius: 12px;
        border: 1px solid #E5EAF1;
    }

    .metric-card {
        background: #FFFFFF;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #E5EAF1;
        box-shadow: 0 2px 8px rgba(0,0,0,0.03);
    }

    .section-title {
        font-size: 21px;
        font-weight: 700;
    }

    [data-testid="stDataFrame"] {
        background-color: #FFFFFF !important;
    }

    [data-testid="stAlert"] p {
        opacity: 1 !important;
    }
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------
# 3. LOAD AI MODEL ARTIFACTS
# ------------------------------------------------------------

@st.cache_resource
def load_models():

    artifact_file = find_project_file(
        "trained_model_artifacts.pkl",
        MODEL_PATH
    )

    if not artifact_file.exists():
        raise FileNotFoundError(
            "Trained AI model file not found. Expected "
            "'models/trained_model_artifacts.pkl' or "
            "'trained_model_artifacts.pkl' in the repository root."
        )

    return joblib.load(artifact_file)


try:

    models = load_models()

    performance_model = models["performance_model"]
    workload_model = models["workload_model"]

    performance_preprocessor = models[
        "performance_preprocessor"
    ]

    workload_preprocessor = models[
        "workload_preprocessor"
    ]

    cluster_mapping = models["cluster_mapping"]
    feature_columns = models["feature_columns"]

except Exception as e:

    st.error(f"AI Model Loading Error: {e}")
    st.stop()

# ------------------------------------------------------------
# 4. LOAD EMPLOYEE DATA
# ------------------------------------------------------------

@st.cache_data
def load_employee_data():

    if SAMPLE_DATA.exists():
        df = pd.read_csv(SAMPLE_DATA)
    else:
        df = pd.DataFrame()

    if LIVE_DATA.exists():

        live_df = pd.read_csv(LIVE_DATA)

        if not live_df.empty:
            df = pd.concat(
                [df, live_df],
                ignore_index=True
            )

    if not df.empty and "Employee_ID" in df.columns:

        df = df.drop_duplicates(
            subset=["Employee_ID"],
            keep="last"
        )

    return df


def save_employee(record):

    new_record = pd.DataFrame([record])

    if LIVE_DATA.exists():

        old_records = pd.read_csv(LIVE_DATA)

        old_records = old_records[
            old_records["Employee_ID"] != record["Employee_ID"]
        ]

        new_record = pd.concat(
            [old_records, new_record],
            ignore_index=True
        )

    new_record.to_csv(LIVE_DATA, index=False)

    load_employee_data.clear()


def get_employees():
    return load_employee_data()

# ------------------------------------------------------------
# 5. AI PREDICTION FUNCTION
# ------------------------------------------------------------

def predict_employee(record):

    experience = float(record["Experience_Years"])

    if experience < 1:
        level = "Fresher"
    elif experience <= 3:
        level = "Junior"
    elif experience <= 7:
        level = "Mid-Level"
    else:
        level = "Senior"

    tasks_assigned = max(
        int(record["Tasks_Assigned"]), 1
    )

    tasks_completed = int(
        record["Tasks_Completed"]
    )

    tasks_pending = tasks_assigned - tasks_completed

    completion = (
        tasks_completed / tasks_assigned
    ) * 100

    working_hours = float(
        record["Working_Hours"]
    )

    overtime = float(
        record["Overtime_Hours"]
    )

    input_data = {
        "Department": record["Department"],
        "Job_Role": record["Job_Role"],
        "Experience_Type": record["Experience_Type"],
        "Experience_Years": experience,
        "Evaluation_Days": int(record["Evaluation_Days"]),
        "Tasks_Assigned": tasks_assigned,
        "Tasks_Completed": tasks_completed,
        "Tasks_Pending": tasks_pending,
        "Completion_Percentage": completion,
        "Attendance": float(record["Attendance"]),
        "Working_Hours": working_hours,
        "Task_Accuracy": float(record["Task_Accuracy"]),
        "Deadline_Success": float(record["Deadline_Success"]),
        "Overtime_Hours": overtime,
        "Task_Complexity": float(record["Task_Complexity"]),
        "Pending_Task_Rate": (
            tasks_pending / tasks_assigned
        ) * 100,
        "Working_Hours_Deviation": abs(
            working_hours - 8
        ),
        "Overtime_Ratio": overtime / max(
            working_hours, 1
        ),
        "Experience_Level": level
    }

    input_df = pd.DataFrame(
        [input_data],
        columns=feature_columns
    )

    performance_input = (
        performance_preprocessor.transform(input_df)
    )

    performance_prediction = (
        performance_model.predict(performance_input)[0]
    )

    workload_input = (
        workload_preprocessor.transform(input_df)
    )

    cluster = int(
        workload_model.predict(workload_input)[0]
    )

    workload_prediction = cluster_mapping[cluster]

    productivity_score = (
        completion * 0.35
        + float(record["Task_Accuracy"]) * 0.25
        + float(record["Attendance"]) * 0.15
        + float(record["Deadline_Success"]) * 0.25
    )

    workload_score = (
        (tasks_assigned / 50) * 25
        + (working_hours / 12) * 20
        + (overtime / 4) * 20
        + (tasks_pending / tasks_assigned) * 20
        + (float(record["Task_Complexity"]) / 10) * 15
    )

    return {
        **input_data,
        "Productivity_Score": round(
            float(np.clip(productivity_score, 0, 100)), 2
        ),
        "Workload_Score": round(
            float(np.clip(workload_score, 0, 100)), 2
        ),
        "Performance_Category": str(performance_prediction),
        "Workload_Category": str(workload_prediction),
        "Predicted_Workload_Cluster": cluster
    }

# ------------------------------------------------------------
# 6. LOGIN SYSTEM
# ------------------------------------------------------------

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "role" not in st.session_state:
    st.session_state.role = None

if "employee_id" not in st.session_state:
    st.session_state.employee_id = None


if not st.session_state.logged_in:

    st.markdown(
        "<h1 style='text-align:center;color:#14243A;'>"
        "WorkPulse AI</h1>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<p style='text-align:center;color:#718096;'>"
        "Employee Productivity & Workload Intelligence"
        "</p>",
        unsafe_allow_html=True
    )

    st.divider()

    left, center, right = st.columns([1, 1.2, 1])

    with center:

        st.subheader("Welcome Back")

        st.write("Login to access your workspace.")

        role = st.selectbox(
            "Select Login Role",
            ["HR / Admin", "Employee"]
        )

        if role == "HR / Admin":

            username = st.text_input("Username")

            password = st.text_input(
                "Password",
                type="password"
            )

            if st.button(
                "Login as HR",
                use_container_width=True
            ):

                if username == "admin" and password == "admin123":

                    st.session_state.logged_in = True
                    st.session_state.role = "HR"

                    st.rerun()

                else:
                    st.error("Invalid HR login credentials.")

        else:

            employee_id = st.text_input("Employee ID")

            password = st.text_input(
                "Password",
                type="password"
            )

            if st.button(
                "Login as Employee",
                use_container_width=True
            ):

                if password == "employee123":

                    employees = get_employees()

                    if (
                        not employees.empty
                        and employee_id in employees["Employee_ID"].astype(str).values
                    ):

                        st.session_state.logged_in = True
                        st.session_state.role = "Employee"
                        st.session_state.employee_id = employee_id

                        st.rerun()

                    else:
                        st.error("Employee ID not found.")

                else:
                    st.error("Invalid employee credentials.")

        st.info(
            "Demo HR: admin / admin123\n\n"
            "Demo Employee: EMP0001 / employee123"
        )

    st.stop()

# ------------------------------------------------------------
# 7. SIDEBAR NAVIGATION
# ------------------------------------------------------------

st.sidebar.title("WorkPulse AI")

st.sidebar.caption("EMPLOYEE INTELLIGENCE PLATFORM")

st.sidebar.divider()

if st.session_state.role == "HR":

    pages = [
        "HR Dashboard",
        "Add Employee",
        "Employee Directory",
        "AI Analysis",
        "Evaluation Reports",
        "Live Monitoring",
        "Camera Setup"
    ]

else:

    pages = [
        "My Employee Portal"
    ]

selected_page = st.sidebar.radio(
    "NAVIGATION",
    pages
)

st.sidebar.divider()

st.sidebar.write(
    f"Logged in as: {st.session_state.role}"
)

if st.sidebar.button(
    "Logout",
    use_container_width=True
):

    st.session_state.logged_in = False
    st.session_state.role = None
    st.session_state.employee_id = None

    st.rerun()

employees = get_employees()

# ------------------------------------------------------------
# 8. HR DASHBOARD
# ------------------------------------------------------------

if selected_page == "HR Dashboard":

    st.markdown(
        "<div class='main-title'>HR Analytics Dashboard</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<div class='subtitle'>"
        "Monitor employee productivity, workload and performance."
        "</div>",
        unsafe_allow_html=True
    )

    st.write("")

    if employees.empty:

        st.warning("No employee records available.")
        st.stop()

    total = len(employees)

    avg_productivity = employees[
        "Productivity_Score"
    ].mean()

    avg_workload = employees[
        "Workload_Score"
    ].mean()

    overloaded = (
        employees["Workload_Category"] == "Overloaded"
    ).sum()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Employees", f"{total:,}")

    c2.metric(
        "Avg Productivity",
        f"{avg_productivity:.1f}/100"
    )

    c3.metric(
        "Avg Workload",
        f"{avg_workload:.1f}/100"
    )

    c4.metric(
        "Overloaded Employees",
        int(overloaded)
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Performance Distribution")

        fig = px.pie(
            employees,
            names="Performance_Category",
            hole=0.55,
            title="Employee Performance"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        st.subheader("Workload Distribution")

        workload_counts = (
            employees["Workload_Category"]
            .value_counts()
            .rename_axis("Workload_Category")
            .reset_index(name="Employee_Count")
        )

        fig = px.bar(
            workload_counts,
            x="Workload_Category",
            y="Employee_Count",
            color="Workload_Category",
            title="Workload Categories"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Department Productivity")

    department_data = (
        employees.groupby("Department")[
            "Productivity_Score"
        ].mean().reset_index()
    )

    fig = px.bar(
        department_data,
        x="Department",
        y="Productivity_Score",
        color="Productivity_Score",
        title="Average Productivity by Department"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Recent Employee Records")

    st.dataframe(
        employees.tail(10),
        use_container_width=True,
        hide_index=True
    )

# ------------------------------------------------------------
# 9. ADD EMPLOYEE
# ------------------------------------------------------------

elif selected_page == "Add Employee":

    st.markdown(
        "<div class='main-title'>Employee Registration</div>",
        unsafe_allow_html=True
    )

    st.write(
        "Register an employee and evaluate their work profile."
    )

    departments = [
        "IT", "HR", "Sales", "Finance", "Marketing"
    ]

    role_options = {
        "IT": [
            "Python Developer",
            "Web Developer",
            "Software Tester",
            "Data Analyst"
        ],
        "HR": [
            "HR Executive",
            "Recruiter",
            "HR Analyst"
        ],
        "Sales": [
            "Sales Executive",
            "Business Analyst",
            "Sales Associate"
        ],
        "Finance": [
            "Accountant",
            "Financial Analyst",
            "Finance Executive"
        ],
        "Marketing": [
            "Digital Marketer",
            "SEO Analyst",
            "Marketing Executive"
        ]
    }

    with st.form("employee_registration"):

        st.subheader("Personal Information")

        col1, col2 = st.columns(2)

        with col1:

            employee_id = st.text_input("Employee ID")

            employee_name = st.text_input("Employee Name")

            department = st.selectbox(
                "Department",
                departments
            )

            job_role = st.selectbox(
                "Job Role",
                role_options[department]
            )

        with col2:

            experience_type = st.selectbox(
                "Experience Type",
                ["Fresher", "Experienced"]
            )

            if experience_type == "Fresher":

                experience_years = st.number_input(
                    "Experience Years",
                    min_value=0.0,
                    max_value=0.9,
                    value=0.0,
                    step=0.1
                )

            else:

                experience_years = st.number_input(
                    "Experience Years",
                    min_value=1.0,
                    max_value=40.0,
                    value=2.0,
                    step=0.5
                )

            evaluation_days = st.selectbox(
                "Evaluation Period",
                [30, 60, 90]
            )

        st.divider()

        st.subheader("Employee Work Information")

        col1, col2, col3 = st.columns(3)

        with col1:

            tasks_assigned = st.number_input(
                "Tasks Assigned",
                min_value=1,
                max_value=200,
                value=30
            )

            tasks_completed = st.number_input(
                "Tasks Completed",
                min_value=0,
                max_value=200,
                value=25
            )

        with col2:

            attendance = st.slider(
                "Attendance %",
                0.0, 100.0, 95.0
            )

            working_hours = st.number_input(
                "Daily Working Hours",
                0.0, 24.0, 8.0
            )

        with col3:

            task_accuracy = st.slider(
                "Task Accuracy %",
                0.0, 100.0, 90.0
            )

            deadline_success = st.slider(
                "Deadline Success %",
                0.0, 100.0, 85.0
            )

        overtime_hours = st.number_input(
            "Daily Overtime Hours",
            0.0, 12.0, 1.0
        )

        task_complexity = st.slider(
            "Average Task Complexity",
            1.0, 10.0, 5.0
        )

        submit = st.form_submit_button(
            "Register & Run AI Analysis",
            use_container_width=True
        )

        if submit:

            if not employee_id.strip() or not employee_name.strip():

                st.error("Employee ID and Name are required.")

            elif tasks_completed > tasks_assigned:

                st.error(
                    "Completed tasks cannot exceed assigned tasks."
                )

            elif (
                employee_id.strip() in employees["Employee_ID"].astype(str).values
                if not employees.empty else False
            ):

                st.error("This Employee ID already exists.")

            else:

                record = {
                    "Employee_ID": employee_id.strip(),
                    "Employee_Name": employee_name.strip(),
                    "Department": department,
                    "Job_Role": job_role,
                    "Experience_Type": experience_type,
                    "Experience_Years": experience_years,
                    "Evaluation_Days": evaluation_days,
                    "Tasks_Assigned": tasks_assigned,
                    "Tasks_Completed": tasks_completed,
                    "Attendance": attendance,
                    "Working_Hours": working_hours,
                    "Task_Accuracy": task_accuracy,
                    "Deadline_Success": deadline_success,
                    "Overtime_Hours": overtime_hours,
                    "Task_Complexity": task_complexity
                }

                try:

                    result = predict_employee(record)

                    result["Employee_ID"] = employee_id.strip()
                    result["Employee_Name"] = employee_name.strip()

                    result["Evaluation_Status"] = (
                        "Pending HR Review"
                    )

                    save_employee(result)

                    st.success(
                        "Employee registered and AI analysis completed!"
                    )

                    st.session_state["last_result"] = result

                except Exception as e:

                    st.error(f"AI Analysis Error: {e}")

    if "last_result" in st.session_state:

        result = st.session_state["last_result"]

        st.divider()

        st.subheader("AI Evaluation Result")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Productivity Score",
            f"{result['Productivity_Score']}/100"
        )

        c2.metric(
            "AI Performance",
            result["Performance_Category"]
        )

        c3.metric(
            "AI Workload",
            result["Workload_Category"]
        )

        st.info(
            "AI results are decision-support indicators. "
            "HR must review the employee's context before "
            "making employment decisions."
        )

# ------------------------------------------------------------
# 10. EMPLOYEE DIRECTORY
# ------------------------------------------------------------

elif selected_page == "Employee Directory":

    st.markdown(
        "<div class='main-title'>Employee Directory</div>",
        unsafe_allow_html=True
    )

    if employees.empty:

        st.warning("No employee records available.")

    else:

        search = st.text_input(
            "Search Employee by ID or Name"
        )

        filtered = employees.copy()

        if search:

            filtered = filtered[
                filtered["Employee_ID"].astype(str).str.contains(
                    search,
                    case=False
                )
                |
                filtered["Employee_Name"].astype(str).str.contains(
                    search,
                    case=False
                )
            ]

        st.write(f"Showing {len(filtered)} employees")

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        if not filtered.empty:

            selected_id = st.selectbox(
                "View Employee Profile",
                filtered["Employee_ID"].astype(str).tolist()
            )

            profile = filtered[
                filtered["Employee_ID"].astype(str) == selected_id
            ].iloc[0]

            st.subheader("Employee Profile")

            st.write("Name:", profile["Employee_Name"])
            st.write("Department:", profile["Department"])
            st.write("Job Role:", profile["Job_Role"])
            st.write("Experience:", profile["Experience_Type"])

            st.metric(
                "Productivity",
                f"{profile['Productivity_Score']:.1f}/100"
            )

            st.metric(
                "Workload",
                f"{profile['Workload_Category']}"
            )

# ------------------------------------------------------------
# 11. AI ANALYSIS
# ------------------------------------------------------------

elif selected_page == "AI Analysis":

    st.markdown(
        "<div class='main-title'>AI Employee Analysis</div>",
        unsafe_allow_html=True
    )

    st.write(
        "Explore AI predictions and workload patterns."
    )

    if employees.empty:

        st.warning("No employee records available.")

    else:

        selected_id = st.selectbox(
            "Select Employee",
            employees["Employee_ID"].astype(str).tolist()
        )

        selected = employees[
            employees["Employee_ID"].astype(str) == selected_id
        ].iloc[0]

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Productivity",
            f"{selected['Productivity_Score']:.1f}/100"
        )

        c2.metric(
            "Performance",
            selected["Performance_Category"]
        )

        c3.metric(
            "Workload",
            selected["Workload_Category"]
        )

        st.subheader("Employee Work Profile")

        metrics = pd.DataFrame({
            "Metric": [
                "Attendance",
                "Task Accuracy",
                "Deadline Success",
                "Completion Percentage"
            ],
            "Score": [
                selected["Attendance"],
                selected["Task_Accuracy"],
                selected["Deadline_Success"],
                selected["Completion_Percentage"]
            ]
        })

        fig = px.bar(
            metrics,
            x="Metric",
            y="Score",
            color="Metric",
            range_y=[0, 100],
            title="Employee Performance Indicators"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.info(
            "These are model predictions based on the "
            "available employee data, not a definitive "
            "measure of an employee's ability."
        )

# ------------------------------------------------------------
# 12. EVALUATION REPORTS
# ------------------------------------------------------------

elif selected_page == "Evaluation Reports":

    st.markdown(
        "<div class='main-title'>Evaluation Reports</div>",
        unsafe_allow_html=True
    )

    if employees.empty:

        st.warning("No employee data available.")

    else:

        evaluation = employees.copy()

        if "Experience_Type" in evaluation.columns:

            freshers = evaluation[
                evaluation["Experience_Type"] == "Fresher"
            ]

            st.metric(
                "Fresher Employees",
                len(freshers)
            )

            if not freshers.empty:

                st.subheader("Fresher Evaluation Summary")

                st.dataframe(
                    freshers[
                        [
                            "Employee_ID",
                            "Employee_Name",
                            "Evaluation_Days",
                            "Productivity_Score",
                            "Performance_Category",
                            "Workload_Category",
                            "Evaluation_Status"
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True
                )

        st.subheader("Employee Report")

        csv_data = evaluation.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Employee Report CSV",
            data=csv_data,
            file_name="employee_evaluation_report.csv",
            mime="text/csv"
        )

# ------------------------------------------------------------
# 13. LIVE EMPLOYEE MONITORING
# ------------------------------------------------------------

elif selected_page == "Live Monitoring":

    st.markdown(
        "<div class='main-title'>Live Employee Monitoring</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<div class='subtitle'>"
        "Transparent status, task sessions and broad "
        "application-category summaries reported by the "
        "employee desktop agent."
        "</div>",
        unsafe_allow_html=True
    )

    def get_monitoring_secret(name, default=""):

        try:

            value = st.secrets.get(name, default)

            if value:
                return str(value)

        except Exception:
            pass

        return os.getenv(name, default)

    function_url = get_monitoring_secret(
        "WORKPULSE_FUNCTION_URL"
    ).strip().rstrip("/")

    publishable_key = get_monitoring_secret(
        "SUPABASE_PUBLISHABLE_KEY"
    ).strip()

    hr_token = get_monitoring_secret(
        "HR_API_TOKEN"
    ).strip()

    if not function_url or not publishable_key or not hr_token:

        st.warning(
            "Monitoring connection is not configured yet. "
            "Add WORKPULSE_FUNCTION_URL, SUPABASE_PUBLISHABLE_KEY "
            "and HR_API_TOKEN to Streamlit Cloud → App settings → Secrets."
        )

        st.code(
            'WORKPULSE_FUNCTION_URL = "https://YOUR_PROJECT.supabase.co/functions/v1/dynamic-task"\n'
            'SUPABASE_PUBLISHABLE_KEY = "YOUR_SB_PUBLISHABLE_KEY"\n'
            'HR_API_TOKEN = "YOUR_HR_API_TOKEN"',
            language="toml"
        )

        st.stop()

    headers = {
        "apikey": publishable_key,
        "Authorization": f"Bearer {hr_token}",
        "Content-Type": "application/json"
    }

    def monitoring_get(action, params=None):

        response = requests.get(
            function_url,
            params={
                "action": action,
                **(params or {})
            },
            headers=headers,
            timeout=20
        )

        if not response.ok:

            try:
                detail = response.json().get(
                    "error",
                    response.text
                )
            except Exception:
                detail = response.text

            raise RuntimeError(
                f"{response.status_code}: {detail}"
            )

        return response.json()

    if st.button(
        "Refresh monitoring data",
        type="primary"
    ):
        st.rerun()

    try:

        presence_data = monitoring_get(
            "hr-presence"
        ).get("employees", [])

        alert_data = monitoring_get(
            "hr-alerts"
        ).get("alerts", [])

        usage_data = monitoring_get(
            "hr-usage"
        ).get("usage", [])

        task_data = monitoring_get(
            "hr-tasks"
        ).get("tasks", [])

    except Exception as exc:

        st.error(
            f"Could not load monitoring data: {exc}"
        )

        st.info(
            "Check that the Edge Function has the HR endpoints "
            "deployed and that the three Streamlit secrets are correct."
        )

        st.stop()

    presence_df = pd.DataFrame(presence_data)
    alerts_df = pd.DataFrame(alert_data)
    usage_df = pd.DataFrame(usage_data)
    tasks_df = pd.DataFrame(task_data)

    if (
        not presence_df.empty
        and not employees.empty
        and "Employee_ID" in employees.columns
    ):

        names = employees[
            ["Employee_ID", "Employee_Name"]
        ].copy()

        names["Employee_ID"] = (
            names["Employee_ID"].astype(str)
        )

        presence_df["employee_id"] = (
            presence_df["employee_id"].astype(str)
        )

        presence_df = presence_df.merge(
            names,
            left_on="employee_id",
            right_on="Employee_ID",
            how="left"
        )

        presence_df["Employee"] = (
            presence_df["Employee_Name"].fillna(
                presence_df["employee_id"]
            )
        )

    elif not presence_df.empty:

        presence_df["Employee"] = (
            presence_df["employee_id"].astype(str)
        )

    active_count = (
        int((presence_df["status"] == "active").sum())
        if not presence_df.empty and "status" in presence_df
        else 0
    )

    idle_count = (
        int((presence_df["status"] == "idle").sum())
        if not presence_df.empty and "status" in presence_df
        else 0
    )

    break_count = (
        int((presence_df["status"] == "break").sum())
        if not presence_df.empty and "status" in presence_df
        else 0
    )

    unacknowledged = (
        int(
            (~alerts_df["acknowledged"].fillna(False).astype(bool)).sum()
        )
        if not alerts_df.empty and "acknowledged" in alerts_df
        else 0
    )

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("Active", active_count)
    m2.metric("Idle", idle_count)
    m3.metric("On Break", break_count)
    m4.metric("Unacknowledged Alerts", unacknowledged)

    st.divider()

    st.subheader("Employee Presence")

    if presence_df.empty:

        st.info(
            "No desktop-agent heartbeat has been received yet."
        )

    else:

        display_cols = [
            c for c in [
                "Employee",
                "employee_id",
                "status",
                "idle_seconds",
                "current_task",
                "last_seen",
                "updated_at"
            ]
            if c in presence_df.columns
        ]

        st.dataframe(
            presence_df[display_cols],
            use_container_width=True,
            hide_index=True
        )

    st.subheader("Manager Alerts")

    if alerts_df.empty:

        st.success("No manager alerts recorded.")

    else:

        pending_alerts = (
            alerts_df[
                ~alerts_df["acknowledged"].fillna(False).astype(bool)
            ]
            if "acknowledged" in alerts_df.columns
            else alerts_df
        )

        st.dataframe(
            pending_alerts,
            use_container_width=True,
            hide_index=True
        )

        if (
            not pending_alerts.empty
            and "id" in pending_alerts.columns
        ):

            alert_id = st.selectbox(
                "Select alert to acknowledge",
                pending_alerts["id"].tolist()
            )

            if st.button("Acknowledge selected alert"):

                response = requests.post(
                    function_url,
                    params={"action": "hr-acknowledge"},
                    headers=headers,
                    json={"alert_id": int(alert_id)},
                    timeout=20
                )

                if response.ok:

                    st.success("Alert acknowledged.")
                    st.rerun()

                else:

                    st.error(
                        f"Could not acknowledge alert: "
                        f"{response.status_code} {response.text}"
                    )

    st.subheader("Application Category Usage")

    st.caption(
        "The desktop agent reports broad categories and durations only. "
        "It does not collect screenshots, keystrokes, browser URLs, "
        "window titles or page contents."
    )

    if usage_df.empty:

        st.info(
            "No application-category usage has been uploaded yet."
        )

    elif (
        "app_category" in usage_df.columns
        and "duration_seconds" in usage_df.columns
    ):

        usage_summary = usage_df.groupby(
            "app_category",
            as_index=False
        )["duration_seconds"].sum()

        usage_summary["Minutes"] = (
            usage_summary["duration_seconds"] / 60
        )

        fig = px.bar(
            usage_summary,
            x="app_category",
            y="Minutes",
            title="Reported time by application category"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            usage_summary[["app_category", "Minutes"]],
            use_container_width=True,
            hide_index=True
        )

    st.subheader("Task Session History")

    if tasks_df.empty:

        st.info("No task sessions have been recorded yet.")

    else:

        st.dataframe(
            tasks_df,
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "Presence and usage are based on employee-consented "
        "desktop-agent reports. Treat these signals as operational "
        "context, not as a standalone measure of employee performance."
    )

# ------------------------------------------------------------
# 14. HR CAMERA SETUP
# ------------------------------------------------------------

elif selected_page == "Camera Setup":

    st.markdown(
        "<div class='main-title'>Employee Camera Setup</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<div class='subtitle'>"
        "Configure individual employee camera PINs securely."
        "</div>",
        unsafe_allow_html=True
    )

    def get_camera_secret(name, default=""):

        try:

            value = st.secrets.get(name, default)

            if value:
                return str(value)

        except Exception:
            pass

        return os.getenv(name, default)

    function_url = get_camera_secret(
        "WORKPULSE_FUNCTION_URL"
    ).strip().rstrip("/")

    publishable_key = get_camera_secret(
        "SUPABASE_PUBLISHABLE_KEY"
    ).strip()

    hr_token = get_camera_secret(
        "HR_API_TOKEN"
    ).strip()

    if not function_url or not publishable_key or not hr_token:

        st.error(
            "Supabase connection is not configured. "
            "Check your Streamlit Cloud secrets."
        )

        st.stop()

    camera_headers = {
        "apikey": publishable_key,
        "Authorization": f"Bearer {hr_token}",
        "Content-Type": "application/json"
    }

    st.subheader("Configure Employee Camera PIN")

    if employees.empty:

        st.warning("No employee records found.")

    else:

        employee_options = employees[
            ["Employee_ID", "Employee_Name"]
        ].copy()

        employee_options["Employee_ID"] = (
            employee_options["Employee_ID"].astype(str)
        )

        employee_options["Display"] = (
            employee_options["Employee_ID"]
            + " - "
            + employee_options["Employee_Name"].astype(str)
        )

        selected_employee = st.selectbox(
            "Select Employee",
            employee_options["Display"].tolist(),
            key="camera_employee_selection"
        )

        selected_record = employee_options[
            employee_options["Display"] == selected_employee
        ].iloc[0]

        selected_employee_id = selected_record["Employee_ID"]

        st.info(
            f"Selected employee: {selected_employee_id}"
        )

        with st.form("camera_pin_setup_form"):

            camera_pin = st.text_input(
                "Create 8-digit Camera PIN",
                type="password",
                max_chars=8,
                help="Use a unique PIN. Do not reuse your account password."
            )

            confirm_pin = st.text_input(
                "Confirm Camera PIN",
                type="password",
                max_chars=8
            )

            submit_pin = st.form_submit_button(
                "Save Employee Camera PIN",
                use_container_width=True
            )

            if submit_pin:

                if (
                    len(camera_pin) != 8
                    or not camera_pin.isdigit()
                ):

                    st.error(
                        "PIN must contain exactly 8 digits."
                    )

                elif camera_pin != confirm_pin:

                    st.error("PINs do not match.")

                else:

                    try:

                        response = requests.post(
                            function_url,
                            params={
                                "action": "hr-set-camera-pin"
                            },
                            headers=camera_headers,
                            json={
                                "employee_id": selected_employee_id,
                                "pin": camera_pin
                            },
                            timeout=30
                        )

                        if response.ok:

                            st.success(
                                "Camera PIN configured successfully!"
                            )

                            st.caption(
                                "The PIN is stored as a salted "
                                "PBKDF2 hash in Supabase."
                            )

                        else:

                            try:

                                error_message = response.json().get(
                                    "error",
                                    response.text
                                )

                            except Exception:

                                error_message = response.text

                            st.error(
                                f"PIN configuration failed: "
                                f"{error_message}"
                            )

                    except requests.RequestException as exc:

                        st.error(
                            f"Supabase connection error: {exc}"
                        )

    st.divider()

    st.subheader("Camera Session Overview")

    if st.button("Refresh Camera Sessions"):

        try:

            response = requests.get(
                function_url,
                params={
                    "action": "hr-camera-sessions"
                },
                headers=camera_headers,
                timeout=20
            )

            if response.ok:

                sessions = response.json().get(
                    "sessions",
                    []
                )

                if sessions:

                    st.dataframe(
                        pd.DataFrame(sessions),
                        use_container_width=True,
                        hide_index=True
                    )

                else:

                    st.info(
                        "No camera sessions recorded yet."
                    )

            else:

                st.error(
                    f"Could not retrieve sessions: {response.text}"
                )

        except requests.RequestException as exc:

            st.error(
                f"Camera session connection error: {exc}"
            )

    st.warning(
        "Camera access must always be initiated by the employee "
        "with explicit consent. HR cannot secretly activate a webcam."
    )

# ------------------------------------------------------------
# 15. EMPLOYEE PORTAL
# ------------------------------------------------------------

elif selected_page == "My Employee Portal":

    st.markdown(
        "<div class='main-title'>My Employee Portal</div>",
        unsafe_allow_html=True
    )

    employee_id = st.session_state.employee_id

    if employees.empty:

        st.warning("Employee data not available.")

    else:

        profile = employees[
            employees["Employee_ID"].astype(str) == employee_id
        ]

        if profile.empty:

            st.error("Employee profile not found.")

        else:

            profile = profile.iloc[0]

            st.subheader(
                f"Welcome, {profile['Employee_Name']}!"
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "My Productivity",
                f"{profile['Productivity_Score']:.1f}/100"
            )

            c2.metric(
                "Performance",
                profile["Performance_Category"]
            )

            c3.metric(
                "Workload",
                profile["Workload_Category"]
            )

            st.divider()

            st.subheader("My Work Summary")

            st.write("Employee ID:", employee_id)
            st.write("Department:", profile["Department"])
            st.write("Job Role:", profile["Job_Role"])
            st.write("Experience:", profile["Experience_Type"])

            st.write(
                "Tasks Assigned:",
                profile["Tasks_Assigned"]
            )

            st.write(
                "Tasks Completed:",
                profile["Tasks_Completed"]
            )

            st.write(
                "Tasks Pending:",
                profile["Tasks_Pending"]
            )

            st.write(
                "Attendance:",
                f"{profile['Attendance']}%"
            )

            st.write(
                "Evaluation Period:",
                f"{profile['Evaluation_Days']} days"
            )

            st.info(
                "Your AI report is intended to support "
                "development and workload discussions."
            )

# ------------------------------------------------------------
# 16. FOOTER
# ------------------------------------------------------------

st.divider()

st.caption(
    "WorkPulse AI | AI Based Employee Productivity "
    "and Workload Monitoring System | Final Year Project"
)

st.caption(
    "AI predictions are advisory only. "
    "Employment decisions require human review."
)
