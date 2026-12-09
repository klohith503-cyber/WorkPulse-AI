
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import requests
import os
import time
import json
from pathlib import Path

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="WorkPulse AI | Employee Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_PATH = Path(__file__).resolve().parent
DATA_PATH = PROJECT_PATH / "data"
MODEL_PATH = PROJECT_PATH / "models"

DATA_PATH.mkdir(parents=True, exist_ok=True)
MODEL_PATH.mkdir(parents=True, exist_ok=True)

LIVE_DATA = DATA_PATH / "live_employee_records.csv"

PASSWORD_RESET_URL = (
    "https://klohith503-cyber.github.io/"
    "WorkPulse-AI/reset-password.html"
)


def find_project_file(filename, folder, fallback_to_root=True):
    candidates = [folder / filename]

    if fallback_to_root:
        candidates.append(PROJECT_PATH / filename)

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    return candidates[0]


SAMPLE_DATA = find_project_file(
    "employee_productivity_dataset.csv",
    DATA_PATH
)

# ============================================================
# 2. PROFESSIONAL DARK THEME
# ============================================================

st.markdown("""
<style>
:root { color-scheme: dark; }

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: #0B1220 !important;
    color: #E5EDF7 !important;
}

[data-testid="stHeader"] {
    background: rgba(11,18,32,.95) !important;
}

[data-testid="stMain"] p,
[data-testid="stMain"] span,
[data-testid="stMain"] label,
[data-testid="stMain"] li,
[data-testid="stMain"] [data-testid="stMarkdownContainer"],
[data-testid="stMain"] [data-testid="stWidgetLabel"],
[data-testid="stMain"] [data-testid="stWidgetLabel"] p {
    color: #D6E2F0 !important;
}

[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4 {
    color: #F1F5F9 !important;
}

[data-testid="stSidebar"] {
    background: #111C30 !important;
    border-right: 1px solid #26364F;
}

[data-testid="stSidebar"] * {
    color: #E5EDF7 !important;
}

.main-title {
    font-size: 30px;
    font-weight: 800;
    color: #F1F5F9;
}

.subtitle {
    color: #94A9C4 !important;
    font-size: 14px;
}

.metric-card,
[data-testid="stMetric"] {
    background: #16243A;
    padding: 15px;
    border: 1px solid #2A3B55;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] { color: #9DB2CA !important; }
[data-testid="stMetricValue"] { color: #F1F5F9 !important; }

[data-testid="stMain"] input,
[data-testid="stMain"] textarea {
    background: #142238 !important;
    color: #F1F5F9 !important;
    -webkit-text-fill-color: #F1F5F9 !important;
    border: 1px solid #344966 !important;
    border-radius: 8px !important;
}

[data-baseweb="select"] > div {
    background: #142238 !important;
    color: #F1F5F9 !important;
    border-color: #344966 !important;
}

[data-baseweb="select"] *,
[role="option"] {
    color: #F1F5F9 !important;
}

[role="listbox"] { background: #142238 !important; }

[data-testid="stDataFrame"] {
    background: #142238 !important;
    border: 1px solid #2A3B55;
    border-radius: 10px;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background: #087F8C;
    color: #FFFFFF !important;
    border: 1px solid #159AA5;
    border-radius: 9px;
    font-weight: 650;
    min-height: 42px;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background: #0B9AA6;
    border-color: #27B6C0;
}

[data-testid="stDownloadButton"] button {
    background: #16243A;
    color: #E5EDF7 !important;
    border: 1px solid #344966;
    border-radius: 9px;
}

[data-testid="stForm"] {
    background: #111C30;
    border: 1px solid #26364F;
    border-radius: 12px;
    padding: 16px;
}

.login-panel {
    background: #111C30;
    border: 1px solid #2A3B55;
    border-radius: 16px;
    padding: 25px;
}

hr { border-color: #26364F !important; }
a { color: #39C6D0 !important; }
</style>
""", unsafe_allow_html=True)

px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = [
    "#20B8C4", "#688BE8", "#9B7AE8", "#E5A84B", "#50C89B"
]

# ============================================================
# 3. SUPABASE CONFIGURATION
# ============================================================

def get_secret(name, default=""):
    try:
        value = st.secrets.get(name, default)
        if value:
            return str(value).strip()
    except Exception:
        pass

    return os.getenv(name, default).strip()


WORKPULSE_URL = get_secret("WORKPULSE_URL").rstrip("/")
WORKPULSE_PUBLISHABLE_KEY = get_secret("WORKPULSE_PUBLISHABLE_KEY")
WORKPULSE_FUNCTION_URL = get_secret("WORKPULSE_FUNCTION_URL").rstrip("/")

if not WORKPULSE_FUNCTION_URL and WORKPULSE_URL:
    WORKPULSE_FUNCTION_URL = (
        WORKPULSE_URL + "/functions/v1/dynamic-task"
    )


def supabase_headers(access_token=None):
    return {
        "apikey": WORKPULSE_PUBLISHABLE_KEY,
        "Authorization": (
            f"Bearer {access_token or WORKPULSE_PUBLISHABLE_KEY}"
        ),
        "Content-Type": "application/json"
    }


def supabase_login(email, password):
    response = requests.post(
        f"{WORKPULSE_URL}/auth/v1/token",
        params={"grant_type": "password"},
        headers=supabase_headers(),
        json={"email": email, "password": password},
        timeout=20
    )

    if not response.ok:
        try:
            data = response.json()
            message = (
                data.get("msg")
                or data.get("message")
                or data.get("error_description")
                or "Login failed."
            )
        except Exception:
            message = "Login failed."

        raise ValueError(message)

    return response.json()


# ============================================================
# 3A. SUPABASE PASSWORD RECOVERY
# ============================================================

def supabase_send_password_recovery(email):
    email = email.strip()

    if not email:
        raise ValueError("Please enter your registered email address.")

    if (
        "@" not in email
        or "." not in email.split("@")[-1]
        or " " in email
    ):
        raise ValueError("Please enter a valid email address.")

    response = requests.post(
        f"{WORKPULSE_URL}/auth/v1/recover",
        params={
            "redirect_to": PASSWORD_RESET_URL
        },
        headers=supabase_headers(),
        json={
            "email": email
        },
        timeout=20
    )

    if not response.ok:
        try:
            data = response.json()
            message = (
                data.get("msg")
                or data.get("message")
                or data.get("error_description")
                or data.get("error")
                or "Unable to request password recovery."
            )
        except Exception:
            message = "Unable to request password recovery."

        raise ValueError(message)

    return True


def get_user_role(user_id, access_token):
    response = requests.get(
        f"{WORKPULSE_URL}/rest/v1/user_roles",
        params={
            "select": "role,employee_id",
            "user_id": f"eq.{user_id}"
        },
        headers=supabase_headers(access_token),
        timeout=20
    )

    if not response.ok:
        raise RuntimeError("Unable to retrieve your WorkPulse account role.")

    rows = response.json()

    if not rows:
        raise ValueError(
            "Your account has no assigned WorkPulse role. Please contact HR."
        )

    return rows[0]


def refresh_supabase_session(refresh_token):
    response = requests.post(
        f"{WORKPULSE_URL}/auth/v1/token",
        params={"grant_type": "refresh_token"},
        headers=supabase_headers(),
        json={"refresh_token": refresh_token},
        timeout=20
    )

    if not response.ok:
        raise ValueError("Your login session has expired.")

    return response.json()


def supabase_logout(access_token):
    try:
        requests.post(
            f"{WORKPULSE_URL}/auth/v1/logout",
            headers=supabase_headers(access_token),
            timeout=10
        )
    except requests.RequestException:
        pass


# ============================================================
# 4. SESSION INITIALIZATION
# ============================================================

SESSION_DEFAULTS = {
    "logged_in": False,
    "role": None,
    "employee_id": None,
    "user_email": None,
    "user_id": None,
    "access_token": None,
    "refresh_token": None,
    "token_expires_at": 0,
    "employee_camera_data": None,
    "hr_camera_data": None,
    "camera_sessions": []
}

for key, value in SESSION_DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


def clear_login_session():
    for key, value in SESSION_DEFAULTS.items():
        st.session_state[key] = value


if not WORKPULSE_URL or not WORKPULSE_PUBLISHABLE_KEY:
    st.error(
        "Supabase authentication is not configured. Check "
        "WORKPULSE_URL and WORKPULSE_PUBLISHABLE_KEY in Streamlit Secrets."
    )
    st.stop()


# ============================================================
# 5. LOGIN SCREEN
# ============================================================

if not st.session_state.logged_in:

    st.markdown("""
    <div style="text-align:center;padding-top:45px;">
        <div style="font-size:44px;">◈</div>
        <h1 style="color:#F1F5F9;font-size:38px;">WorkPulse AI</h1>
        <p style="color:#94A9C4;">
            Employee Productivity & Workload Intelligence
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")
    left, center, right = st.columns([1, 1.1, 1])

    with center:
        st.markdown('<div class="login-panel">', unsafe_allow_html=True)
        st.subheader("Welcome Back")
        st.caption("Sign in using your registered account.")

        # ----------------------------------------------------
        # NORMAL LOGIN FORM
        # ----------------------------------------------------

        with st.form("supabase_login_form"):
            email = st.text_input(
                "Email address",
                placeholder="Enter your registered email"
            )

            password = st.text_input(
                "Password",
                type="password",
                placeholder="Enter your password"
            )

            submitted = st.form_submit_button(
                "Sign In",
                use_container_width=True
            )

        st.markdown("</div>", unsafe_allow_html=True)

        # ----------------------------------------------------
        # FORGOT PASSWORD FORM
        # ----------------------------------------------------

        st.write("")

        with st.expander("Forgot Password?"):
            st.caption(
                "Enter your registered email address. "
                "Supabase will send a secure password recovery link."
            )

            with st.form("password_recovery_form"):
                recovery_email = st.text_input(
                    "Registered Email Address",
                    placeholder="Enter your registered email",
                    key="recovery_email"
                )

                recovery_submitted = st.form_submit_button(
                    "Send Password Reset Link",
                    use_container_width=True
                )

            if recovery_submitted:
                if not recovery_email.strip():
                    st.error("Please enter your registered email address.")
                else:
                    try:
                        supabase_send_password_recovery(recovery_email)

                        st.success(
                            "If an account exists for this email, "
                            "a password recovery email has been requested. "
                            "Please check your inbox and spam folder."
                        )

                    except ValueError as exc:
                        st.error(str(exc))

                    except requests.RequestException:
                        st.error(
                            "Unable to contact Supabase. "
                            "Please try again later."
                        )

        # ----------------------------------------------------
        # LOGIN PROCESSING
        # ----------------------------------------------------

        if submitted:
            if not email.strip() or not password:
                st.error("Enter your email and password.")
            else:
                try:
                    auth = supabase_login(email.strip(), password)

                    user = auth.get("user", {})
                    access_token = auth.get("access_token")
                    refresh_token = auth.get("refresh_token")

                    if (
                        not user.get("id")
                        or not access_token
                        or not refresh_token
                    ):
                        raise ValueError(
                            "Incomplete authentication response."
                        )

                    role_data = get_user_role(
                        user["id"],
                        access_token
                    )

                    assigned_role = role_data.get("role")
                    assigned_employee_id = role_data.get("employee_id")

                    if assigned_role not in ("hr_admin", "employee"):
                        raise ValueError(
                            "Your account role is not authorized."
                        )

                    if (
                        assigned_role == "employee"
                        and not assigned_employee_id
                    ):
                        raise ValueError(
                            "Your employee account has no assigned "
                            "Employee ID. Please contact HR."
                        )

                    st.session_state.logged_in = True
                    st.session_state.role = assigned_role

                    st.session_state.employee_id = (
                        str(assigned_employee_id)
                        if assigned_employee_id else None
                    )

                    st.session_state.user_email = user.get("email")
                    st.session_state.user_id = user["id"]
                    st.session_state.access_token = access_token
                    st.session_state.refresh_token = refresh_token

                    st.session_state.token_expires_at = (
                        time.time()
                        + int(auth.get("expires_in", 3600))
                    )

                    st.rerun()

                except Exception as exc:
                    st.error(str(exc))

    st.stop()


# ============================================================
# 6. SESSION REFRESH AND ROLE VERIFICATION
# ============================================================

try:
    if time.time() >= st.session_state.token_expires_at - 90:
        refreshed = refresh_supabase_session(
            st.session_state.refresh_token
        )

        st.session_state.access_token = refreshed["access_token"]
        st.session_state.refresh_token = refreshed["refresh_token"]

        st.session_state.token_expires_at = (
            time.time()
            + int(refreshed.get("expires_in", 3600))
        )

    verified_role = get_user_role(
        st.session_state.user_id,
        st.session_state.access_token
    )

    if verified_role.get("role") != st.session_state.role:
        raise ValueError("Your account permissions have changed.")

    if (
        verified_role.get("role") == "employee"
        and str(verified_role.get("employee_id"))
        != str(st.session_state.employee_id)
    ):
        raise ValueError("Your employee account mapping has changed.")

except Exception:
    clear_login_session()
    st.warning(
        "Your session could not be verified. Please sign in again."
    )
    st.rerun()


# ============================================================
# 7. EDGE FUNCTION REQUESTS
# ============================================================

def authenticated_function_headers():
    return {
        "apikey": WORKPULSE_PUBLISHABLE_KEY,
        "Authorization": f"Bearer {st.session_state.access_token}",
        "Content-Type": "application/json"
    }


def function_get(action, params=None):
    if not WORKPULSE_FUNCTION_URL:
        raise RuntimeError(
            "WorkPulse Edge Function URL is not configured."
        )

    response = requests.get(
        WORKPULSE_FUNCTION_URL,
        params={"action": action, **(params or {})},
        headers=authenticated_function_headers(),
        timeout=25
    )

    if not response.ok:
        try:
            message = response.json().get("error", response.text)
        except Exception:
            message = response.text

        raise RuntimeError(f"{response.status_code}: {message}")

    return response.json()


def function_post(action, payload):
    if not WORKPULSE_FUNCTION_URL:
        raise RuntimeError(
            "WorkPulse Edge Function URL is not configured."
        )

    response = requests.post(
        WORKPULSE_FUNCTION_URL,
        params={"action": action},
        headers=authenticated_function_headers(),
        json=payload,
        timeout=25
    )

    if not response.ok:
        try:
            message = response.json().get("error", response.text)
        except Exception:
            message = response.text

        raise RuntimeError(f"{response.status_code}: {message}")

    return response.json()


# ============================================================
# 8. LIVEKIT VIDEO COMPONENTS
# ============================================================

def render_livekit_publisher(camera_data):
    """
    Employee-side LiveKit publisher.
    The employee must click Start Camera inside the video panel.
    Only video is requested; no microphone is activated.
    """

    config = json.dumps(camera_data)

    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <script src="https://cdn.jsdelivr.net/npm/livekit-client/dist/livekit-client.umd.min.js"></script>
        <style>
            body {
                margin: 0;
                padding: 12px;
                background: #111C30;
                color: #E5EDF7;
                font-family: Arial, sans-serif;
            }
            .panel {
                border: 1px solid #344966;
                border-radius: 12px;
                padding: 14px;
            }
            video {
                width: 100%;
                max-height: 360px;
                background: #050A12;
                border-radius: 10px;
                object-fit: contain;
            }
            button {
                background: #087F8C;
                color: white;
                border: 0;
                border-radius: 8px;
                padding: 12px 18px;
                margin: 8px 5px 8px 0;
                cursor: pointer;
                font-weight: bold;
            }
            button.stop { background: #B83245; }
            #status { color: #A9C2DC; margin: 10px 0; }
        </style>
    </head>
    <body>
        <div class="panel">
            <h3>Employee Camera</h3>
            <p>
                Your camera remains off until you click Start Camera.
                You can stop the stream whenever you choose.
            </p>
            <video id="localVideo" autoplay playsinline muted></video>
            <div id="status">Camera is currently off.</div>
            <button id="startButton">Start Camera</button>
            <button id="stopButton" class="stop" disabled>Stop Camera</button>
        </div>

        <script>
        const config = __CAMERA_CONFIG__;

        let room = null;
        let localTrack = null;

        const statusElement = document.getElementById("status");
        const startButton = document.getElementById("startButton");
        const stopButton = document.getElementById("stopButton");
        const videoElement = document.getElementById("localVideo");

        function setStatus(message) {
            statusElement.textContent = message;
        }

        async function stopCamera() {
            try {
                if (localTrack) {
                    localTrack.stop();
                    localTrack = null;
                }

                if (room) {
                    await room.disconnect();
                    room = null;
                }

                videoElement.srcObject = null;
                startButton.disabled = false;
                stopButton.disabled = true;

                setStatus(
                    "Camera stopped. Use the Stop Camera Session button "
                    + "in WorkPulse to close the server session."
                );

            } catch (error) {
                setStatus("Camera stop error: " + error.message);
            }
        }

        startButton.addEventListener("click", async () => {
            startButton.disabled = true;

            try {
                if (!window.LivekitClient) {
                    throw new Error("LiveKit SDK could not be loaded.");
                }

                setStatus("Requesting camera permission...");

                const LK = window.LivekitClient;

                localTrack = await LK.createLocalVideoTrack();

                localTrack.attach(videoElement);

                setStatus("Connecting to secure video room...");

                room = new LK.Room({
                    adaptiveStream: true,
                    dynacast: true
                });

                await room.connect(config.server_url, config.token);

                await room.localParticipant.publishTrack(localTrack);

                setStatus(
                    "Camera is LIVE. Your authorized HR viewer "
                    + "can now connect."
                );

                stopButton.disabled = false;

            } catch (error) {
                if (localTrack) {
                    localTrack.stop();
                    localTrack = null;
                }

                if (room) {
                    await room.disconnect();
                    room = null;
                }

                videoElement.srcObject = null;
                startButton.disabled = false;

                setStatus(
                    "Unable to start camera: "
                    + (error.message || "Unknown error")
                    + ". Check browser camera permission and try again."
                );
            }
        });

        stopButton.addEventListener("click", stopCamera);
        </script>
    </body>
    </html>
    """.replace("__CAMERA_CONFIG__", config)

    components.html(html, height=520, scrolling=False)


def render_livekit_viewer(camera_data):
    """
    HR-side LiveKit subscriber.
    Receives video only from the selected employee room.
    """

    config = json.dumps(camera_data)

    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <script src="https://cdn.jsdelivr.net/npm/livekit-client/dist/livekit-client.umd.min.js"></script>
        <style>
            body {
                margin: 0;
                padding: 12px;
                background: #111C30;
                color: #E5EDF7;
                font-family: Arial, sans-serif;
            }
            .panel {
                border: 1px solid #344966;
                border-radius: 12px;
                padding: 14px;
            }
            video {
                width: 100%;
                max-height: 420px;
                background: #050A12;
                border-radius: 10px;
                object-fit: contain;
            }
            #status { color: #A9C2DC; margin: 10px 0; }
        </style>
    </head>
    <body>
        <div class="panel">
            <h3>Live Employee Video</h3>
            <video id="remoteVideo" autoplay playsinline controls></video>
            <div id="status">Connecting to employee camera...</div>
        </div>

        <script>
        const config = __CAMERA_CONFIG__;

        const videoElement = document.getElementById("remoteVideo");
        const statusElement = document.getElementById("status");

        async function startViewer() {
            try {
                if (!window.LivekitClient) {
                    throw new Error("LiveKit SDK could not be loaded.");
                }

                const LK = window.LivekitClient;

                const room = new LK.Room({
                    adaptiveStream: true,
                    dynacast: true
                });

                room.on(LK.RoomEvent.TrackSubscribed, (track) => {
                    if (track.kind === LK.Track.Kind.Video) {
                        track.attach(videoElement);
                        statusElement.textContent =
                            "Connected: receiving employee video.";
                    }
                });

                room.on(LK.RoomEvent.TrackUnsubscribed, (track) => {
                    track.detach(videoElement);
                    statusElement.textContent =
                        "Employee video track ended.";
                });

                room.on(LK.RoomEvent.Disconnected, () => {
                    statusElement.textContent =
                        "Disconnected from employee camera.";
                });

                await room.connect(config.server_url, config.token);

                statusElement.textContent =
                    "Connected to the employee room. Waiting for video...";

                room.remoteParticipants.forEach((participant) => {
                    participant.trackPublications.forEach((publication) => {
                        if (publication.track) {
                            publication.track.attach(videoElement);
                            statusElement.textContent =
                                "Connected: receiving employee video.";
                        }
                    });
                });

            } catch (error) {
                statusElement.textContent =
                    "Viewer connection failed: " + error.message;
            }
        }

        startViewer();
        </script>
    </body>
    </html>
    """.replace("__CAMERA_CONFIG__", config)

    components.html(html, height=560, scrolling=False)


# ============================================================
# 9. LOAD AI MODELS
# ============================================================

@st.cache_resource
def load_models():
    artifact_file = find_project_file(
        "trained_model_artifacts.pkl",
        MODEL_PATH
    )

    if not artifact_file.exists():
        raise FileNotFoundError(
            "Trained AI model file not found. Expected "
            "models/trained_model_artifacts.pkl or "
            "trained_model_artifacts.pkl in the repository root."
        )

    return joblib.load(artifact_file)


try:
    models = load_models()

    performance_model = models["performance_model"]
    workload_model = models["workload_model"]
    performance_preprocessor = models["performance_preprocessor"]
    workload_preprocessor = models["workload_preprocessor"]
    cluster_mapping = models["cluster_mapping"]
    feature_columns = models["feature_columns"]

except Exception as exc:
    st.error(f"AI Model Loading Error: {exc}")
    st.stop()


# ============================================================
# 10. EMPLOYEE DATA
# ============================================================

@st.cache_data
def load_employee_data():
    if SAMPLE_DATA.exists():
        df = pd.read_csv(SAMPLE_DATA)
    else:
        df = pd.DataFrame()

    if LIVE_DATA.exists():
        live_df = pd.read_csv(LIVE_DATA)

        if not live_df.empty:
            df = pd.concat([df, live_df], ignore_index=True)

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
            old_records["Employee_ID"].astype(str)
            != str(record["Employee_ID"])
        ]

        new_record = pd.concat(
            [old_records, new_record],
            ignore_index=True
        )

    new_record.to_csv(LIVE_DATA, index=False)
    load_employee_data.clear()


def get_employees():
    return load_employee_data()


all_employees = get_employees()

if st.session_state.role == "employee":
    if all_employees.empty:
        employees = pd.DataFrame()
    else:
        employees = all_employees[
            all_employees["Employee_ID"].astype(str)
            == str(st.session_state.employee_id)
        ].copy()
else:
    employees = all_employees.copy()


# ============================================================
# 11. AI PREDICTION FUNCTION
# ============================================================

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

    tasks_assigned = max(int(record["Tasks_Assigned"]), 1)
    tasks_completed = int(record["Tasks_Completed"])
    tasks_pending = tasks_assigned - tasks_completed
    completion = (tasks_completed / tasks_assigned) * 100

    working_hours = float(record["Working_Hours"])
    overtime = float(record["Overtime_Hours"])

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
        "Working_Hours_Deviation": abs(working_hours - 8),
        "Overtime_Ratio": overtime / max(working_hours, 1),
        "Experience_Level": level
    }

    input_df = pd.DataFrame(
        [input_data],
        columns=feature_columns
    )

    performance_input = performance_preprocessor.transform(input_df)

    performance_prediction = performance_model.predict(
        performance_input
    )[0]

    workload_input = workload_preprocessor.transform(input_df)

    cluster = int(workload_model.predict(workload_input)[0])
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


# ============================================================
# 12. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown("""
<div style="padding:8px 0 15px 0;">
    <div style="font-size:30px;">◈</div>
    <div style="font-size:23px;font-weight:800;">WorkPulse AI</div>
    <div style="font-size:11px;color:#8EA7C5;">
        EMPLOYEE INTELLIGENCE PLATFORM
    </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.divider()

if st.session_state.role == "hr_admin":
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
    pages = ["My Employee Portal"]

selected_page = st.sidebar.radio("NAVIGATION", pages)

st.sidebar.divider()
st.sidebar.caption("SIGNED IN ACCOUNT")
st.sidebar.write(st.session_state.user_email)

st.sidebar.caption(
    "Role: " + st.session_state.role.replace("_", " ").title()
)

if st.session_state.employee_id:
    st.sidebar.caption(
        "Employee ID: " + st.session_state.employee_id
    )

if st.sidebar.button("Logout", use_container_width=True):
    current_token = st.session_state.access_token

    if st.session_state.role == "employee":
        try:
            function_post("camera-employee-stop", {})
        except Exception:
            pass

    supabase_logout(current_token)
    clear_login_session()
    st.rerun()


# ============================================================
# 13. HR DASHBOARD
# ============================================================

if selected_page == "HR Dashboard":
    st.markdown(
        "<div class='main-title'>HR Analytics Dashboard</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<div class='subtitle'>Monitor employee productivity, "
        "workload and performance.</div>",
        unsafe_allow_html=True
    )

    if employees.empty:
        st.warning("No employee records available.")
        st.stop()

    total = len(employees)
    avg_productivity = employees["Productivity_Score"].mean()
    avg_workload = employees["Workload_Score"].mean()

    overloaded = (
        employees["Workload_Category"] == "Overloaded"
    ).sum()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Employees", f"{total:,}")
    c2.metric("Avg Productivity", f"{avg_productivity:.1f}/100")
    c3.metric("Avg Workload", f"{avg_workload:.1f}/100")
    c4.metric("Overloaded Employees", int(overloaded))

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

        st.plotly_chart(fig, use_container_width=True)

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

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Department Productivity")

    department_data = (
        employees.groupby("Department")["Productivity_Score"]
        .mean()
        .reset_index()
    )

    fig = px.bar(
        department_data,
        x="Department",
        y="Productivity_Score",
        color="Productivity_Score",
        title="Average Productivity by Department"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Recent Employee Records")

    st.dataframe(
        employees.tail(10),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 14. ADD EMPLOYEE
# ============================================================

elif selected_page == "Add Employee":
    st.markdown(
        "<div class='main-title'>Employee Registration</div>",
        unsafe_allow_html=True
    )

    departments = ["IT", "HR", "Sales", "Finance", "Marketing"]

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
            department = st.selectbox("Department", departments)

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
                "Tasks Assigned", 1, 200, 30
            )

            tasks_completed = st.number_input(
                "Tasks Completed", 0, 200, 25
            )

        with col2:
            attendance = st.slider(
                "Attendance %", 0.0, 100.0, 95.0
            )

            working_hours = st.number_input(
                "Daily Working Hours", 0.0, 24.0, 8.0
            )

        with col3:
            task_accuracy = st.slider(
                "Task Accuracy %", 0.0, 100.0, 90.0
            )

            deadline_success = st.slider(
                "Deadline Success %", 0.0, 100.0, 85.0
            )

        overtime_hours = st.number_input(
            "Daily Overtime Hours", 0.0, 12.0, 1.0
        )

        task_complexity = st.slider(
            "Average Task Complexity", 1.0, 10.0, 5.0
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
                not employees.empty
                and employee_id.strip()
                in employees["Employee_ID"].astype(str).values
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

                    result["Evaluation_Status"] = "Pending HR Review"

                    save_employee(result)

                    st.success(
                        "Employee registered and AI analysis completed!"
                    )

                    st.session_state["last_result"] = result
                    employees = get_employees()

                except Exception as exc:
                    st.error(f"AI Analysis Error: {exc}")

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
            "AI results are decision-support indicators. HR must review "
            "employee context before making employment decisions."
        )


# ============================================================
# 15. EMPLOYEE DIRECTORY
# ============================================================

elif selected_page == "Employee Directory":
    st.markdown(
        "<div class='main-title'>Employee Directory</div>",
        unsafe_allow_html=True
    )

    if employees.empty:
        st.warning("No employee records available.")

    else:
        search = st.text_input("Search Employee by ID or Name")

        filtered = employees.copy()

        if search:
            filtered = filtered[
                filtered["Employee_ID"].astype(str).str.contains(
                    search,
                    case=False,
                    na=False
                )
                |
                filtered["Employee_Name"].astype(str).str.contains(
                    search,
                    case=False,
                    na=False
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
                profile["Workload_Category"]
            )


# ============================================================
# 16. AI ANALYSIS
# ============================================================

elif selected_page == "AI Analysis":
    st.markdown(
        "<div class='main-title'>AI Employee Analysis</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<div class='subtitle'>Explore AI predictions and "
        "workload patterns.</div>",
        unsafe_allow_html=True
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

        st.plotly_chart(fig, use_container_width=True)

        st.info(
            "These are model predictions based on available employee data, "
            "not a definitive measure of ability."
        )


# ============================================================
# 17. EVALUATION REPORTS
# ============================================================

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

            st.metric("Fresher Employees", len(freshers))

            if not freshers.empty:
                st.subheader("Fresher Evaluation Summary")

                report_columns = [
                    "Employee_ID",
                    "Employee_Name",
                    "Evaluation_Days",
                    "Productivity_Score",
                    "Performance_Category",
                    "Workload_Category",
                    "Evaluation_Status"
                ]

                report_columns = [
                    column for column in report_columns
                    if column in freshers.columns
                ]

                st.dataframe(
                    freshers[report_columns],
                    use_container_width=True,
                    hide_index=True
                )

        st.subheader("Employee Report")

        csv_data = evaluation.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Employee Report CSV",
            data=csv_data,
            file_name="employee_evaluation_report.csv",
            mime="text/csv"
        )


# ============================================================
# 18. LIVE EMPLOYEE MONITORING
# ============================================================

elif selected_page == "Live Monitoring":
    st.markdown(
        "<div class='main-title'>Live Employee Monitoring</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<div class='subtitle'>Transparent status, task sessions and "
        "broad application-category summaries reported by the employee "
        "desktop agent.</div>",
        unsafe_allow_html=True
    )

    if st.button("Refresh Monitoring Data", type="primary"):
        st.rerun()

    try:
        presence_data = function_get("hr-presence").get("employees", [])
        alert_data = function_get("hr-alerts").get("alerts", [])
        usage_data = function_get("hr-usage").get("usage", [])
        task_data = function_get("hr-tasks").get("tasks", [])

    except Exception as exc:
        st.error(f"Could not load monitoring data: {exc}")

        st.info(
            "The HR endpoint requires a valid Supabase hr_admin account."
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

        names["Employee_ID"] = names["Employee_ID"].astype(str)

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
            (
                ~alerts_df["acknowledged"]
                .fillna(False)
                .astype(bool)
            ).sum()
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
            column for column in [
                "Employee",
                "employee_id",
                "status",
                "idle_seconds",
                "current_task",
                "last_seen",
                "updated_at"
            ]
            if column in presence_df.columns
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
                ~alerts_df["acknowledged"]
                .fillna(False)
                .astype(bool)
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

            if st.button("Acknowledge Selected Alert"):
                try:
                    function_post(
                        "hr-acknowledge",
                        {"alert_id": int(alert_id)}
                    )

                    st.success("Alert acknowledged.")
                    st.rerun()

                except Exception as exc:
                    st.error(
                        f"Could not acknowledge alert: {exc}"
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
            title="Reported Time by Application Category"
        )

        st.plotly_chart(fig, use_container_width=True)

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
        "Presence and usage are based on employee-consented desktop-agent "
        "reports. Treat these signals as operational context, not as a "
        "standalone measure of performance."
    )


# ============================================================
# 19. HR CAMERA SETUP
# ============================================================

elif selected_page == "Camera Setup":
    st.markdown(
        "<div class='main-title'>Employee Camera Setup</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<div class='subtitle'>Configure employee camera credentials "
        "and view active consent-based camera sessions.</div>",
        unsafe_allow_html=True
    )

    st.warning(
        "Camera access must always be initiated by the employee with "
        "explicit consent. HR cannot secretly activate a webcam."
    )

    if employees.empty:
        st.warning("No employee records found.")

    else:
        st.subheader("Configure Employee Camera PIN")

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

        with st.form("camera_pin_setup_form"):
            camera_pin = st.text_input(
                "Create 8-digit Camera PIN",
                type="password",
                max_chars=8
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
                if len(camera_pin) != 8 or not camera_pin.isdigit():
                    st.error(
                        "PIN must contain exactly 8 digits."
                    )

                elif camera_pin != confirm_pin:
                    st.error("PINs do not match.")

                else:
                    try:
                        function_post(
                            "hr-set-camera-pin",
                            {
                                "employee_id": selected_employee_id,
                                "pin": camera_pin
                            }
                        )

                        st.success(
                            "Camera PIN configured successfully."
                        )

                        st.caption(
                            "The PIN is stored as a salted PBKDF2 hash "
                            "in Supabase."
                        )

                    except Exception as exc:
                        st.error(
                            f"PIN configuration failed: {exc}"
                        )

    st.divider()
    st.subheader("Camera Session Overview")

    if st.button("Refresh Camera Sessions"):
        try:
            sessions = function_get(
                "hr-camera-sessions"
            ).get("sessions", [])

            st.session_state.camera_sessions = sessions

            if sessions:
                st.dataframe(
                    pd.DataFrame(sessions),
                    use_container_width=True,
                    hide_index=True
                )

            else:
                st.info("No camera sessions recorded yet.")

        except Exception as exc:
            st.error(
                f"Could not retrieve camera sessions: {exc}"
            )

    sessions = st.session_state.camera_sessions

    if sessions:
        sessions_df = pd.DataFrame(sessions)

        if "status" in sessions_df.columns:
            active_sessions = sessions_df[
                sessions_df["status"].astype(str).str.lower() == "active"
            ].copy()

        else:
            active_sessions = pd.DataFrame()

        if (
            not active_sessions.empty
            and "consent_given" in active_sessions.columns
        ):
            active_sessions = active_sessions[
                active_sessions["consent_given"]
                .fillna(False)
                .astype(bool)
            ]

        if (
            not active_sessions.empty
            and "employee_id" in active_sessions.columns
        ):
            st.divider()
            st.subheader("Open Employee Live Camera")

            camera_employee_id = st.selectbox(
                "Choose active employee camera",
                active_sessions["employee_id"]
                .astype(str)
                .unique()
                .tolist(),
                key="hr_live_camera_employee"
            )

            if st.button("Connect to Employee Live Video"):
                try:
                    camera_data = function_post(
                        "camera-hr-token",
                        {"employee_id": camera_employee_id}
                    )

                    required = [
                        "server_url",
                        "room_name",
                        "identity",
                        "token"
                    ]

                    if not all(
                        camera_data.get(k) for k in required
                    ):
                        raise RuntimeError(
                            "The camera token response is incomplete."
                        )

                    st.session_state.hr_camera_data = camera_data

                    st.success(
                        "HR video access token received."
                    )

                except Exception as exc:
                    st.session_state.hr_camera_data = None

                    st.error(
                        f"Could not connect to employee camera: {exc}"
                    )

        else:
            st.info(
                "There are no active, consented employee camera sessions."
            )

    if st.session_state.hr_camera_data:
        st.divider()
        st.subheader("HR Live Video Viewer")

        render_livekit_viewer(
            st.session_state.hr_camera_data
        )

        if st.button("Close HR Video Viewer"):
            st.session_state.hr_camera_data = None
            st.rerun()


# ============================================================
# 20. EMPLOYEE PORTAL
# ============================================================

elif selected_page == "My Employee Portal":
    st.markdown(
        "<div class='main-title'>My Employee Portal</div>",
        unsafe_allow_html=True
    )

    employee_id = str(st.session_state.employee_id)

    if employees.empty:
        st.warning(
            "Your employee profile is not available yet. Please contact HR."
        )

    else:
        profile_data = employees[
            employees["Employee_ID"].astype(str) == employee_id
        ]

        if profile_data.empty:
            st.error(
                "Your employee profile could not be found."
            )

        else:
            profile = profile_data.iloc[0]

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
            st.write("Tasks Assigned:", profile["Tasks_Assigned"])
            st.write("Tasks Completed:", profile["Tasks_Completed"])
            st.write("Tasks Pending:", profile["Tasks_Pending"])
            st.write("Attendance:", f"{profile['Attendance']}%")

            st.write(
                "Evaluation Period:",
                f"{profile['Evaluation_Days']} days"
            )

            st.info(
                "Your AI report is intended to support development "
                "and workload discussions."
            )

            # ------------------------------------------------
            # EMPLOYEE CAMERA CONTROLS
            # ------------------------------------------------

            st.divider()
            st.subheader("My Camera & Live Monitoring")

            st.info(
                "Your camera is optional. It will remain off until "
                "you explicitly agree and click Start Camera. "
                "You can stop it whenever you want."
            )

            consent_given = st.checkbox(
                "I understand and consent to sharing my live camera "
                "video with authorized HR personnel during this session.",
                key="employee_camera_consent"
            )

            if st.button(
                "Prepare Camera Session",
                use_container_width=True
            ):
                if not consent_given:
                    st.error(
                        "Please provide your consent before preparing "
                        "a camera session."
                    )

                else:
                    try:
                        camera_data = function_post(
                            "camera-employee-token",
                            {"consent_given": True}
                        )

                        required = [
                            "server_url",
                            "room_name",
                            "identity",
                            "token"
                        ]

                        if not all(
                            camera_data.get(k) for k in required
                        ):
                            raise RuntimeError(
                                "The camera token response is incomplete."
                            )

                        st.session_state.employee_camera_data = camera_data

                        st.success(
                            "Camera session prepared. Your camera is "
                            "still OFF. Click Start Camera below when ready."
                        )

                    except Exception as exc:
                        st.session_state.employee_camera_data = None

                        st.error(
                            f"Could not prepare camera session: {exc}"
                        )

            if st.session_state.employee_camera_data:
                st.divider()
                st.subheader("Camera Control Panel")

                render_livekit_publisher(
                    st.session_state.employee_camera_data
                )

                st.warning(
                    "After stopping the video inside the camera panel, "
                    "also click the button below to close the server-side "
                    "camera session."
                )

                if st.button(
                    "Stop Camera Session",
                    type="primary",
                    use_container_width=True
                ):
                    try:
                        function_post(
                            "camera-employee-stop",
                            {}
                        )

                        st.session_state.employee_camera_data = None

                        st.success(
                            "Your camera session has been stopped."
                        )

                        st.rerun()

                    except Exception as exc:
                        st.error(
                            f"Could not stop the server camera session: {exc}"
                        )

            else:
                st.caption("Camera status: Not connected.")


# ============================================================
# 21. FOOTER
# ============================================================

st.divider()

st.caption(
    "WorkPulse AI | AI-Based Employee Productivity "
    "and Workload Monitoring System"
)

st.caption(
    "AI predictions are advisory only. Employment decisions require "
    "human review."
)

st.caption(
    "Employee monitoring must remain transparent, proportionate "
    "and consent-based."
)
