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

PASSWORD_RESET_URL = (
    "https://klohith503-cyber.github.io/"
    "WorkPulse-AI/reset-password.html"
)

SIGNUP_REDIRECT_URL = (
    "https://workpulse-ai-dulrxwxpa8a6c7keeyppdf.streamlit.app/"
)

# Retained for compatibility with the existing deployment.
LEGACY_ORGANIZATION_ID = "04f78ca9-ede7-490a-9fb6-210bec64e9f0"


def find_project_file(filename, folder, fallback_to_root=True):
    candidates = [folder / filename]

    if fallback_to_root:
        candidates.append(PROJECT_PATH / filename)

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    return candidates[0]


# ============================================================
# 2. PROFESSIONAL DARK THEME
# ============================================================

st.markdown("""
<style>
:root { color-scheme: dark; }

.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"] {
    background:#0B1220 !important;
    color:#E5EDF7 !important;
}

[data-testid="stHeader"] {
    background:rgba(11,18,32,.95)!important;
}

[data-testid="stMain"] p,
[data-testid="stMain"] span,
[data-testid="stMain"] label,
[data-testid="stMain"] li,
[data-testid="stMain"] [data-testid="stMarkdownContainer"],
[data-testid="stMain"] [data-testid="stWidgetLabel"],
[data-testid="stMain"] [data-testid="stWidgetLabel"] p {
    color:#D6E2F0 !important;
}

[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4 {
    color:#F1F5F9 !important;
}

[data-testid="stSidebar"] {
    background:#111C30 !important;
    border-right:1px solid #26364F;
}

[data-testid="stSidebar"] * {
    color:#E5EDF7 !important;
}

.main-title {
    font-size:30px;
    font-weight:800;
    color:#F1F5F9;
}

.subtitle {
    color:#94A9C4 !important;
    font-size:14px;
}

.metric-card,[data-testid="stMetric"] {
    background:#16243A;
    padding:15px;
    border:1px solid #2A3B55;
    border-radius:12px;
}

[data-testid="stMetricLabel"] {
    color:#9DB2CA !important;
}

[data-testid="stMetricValue"] {
    color:#F1F5F9 !important;
}

[data-testid="stMain"] input,
[data-testid="stMain"] textarea {
    background:#142238 !important;
    color:#F1F5F9 !important;
    -webkit-text-fill-color:#F1F5F9 !important;
    border:1px solid #344966 !important;
    border-radius:8px !important;
}

[data-baseweb="select"] > div {
    background:#142238 !important;
    color:#F1F5F9 !important;
    border-color:#344966 !important;
}

[data-baseweb="select"] *,
[role="option"] {
    color:#F1F5F9 !important;
}

[role="listbox"] {
    background:#142238 !important;
}

[data-testid="stDataFrame"] {
    background:#142238 !important;
    border:1px solid #2A3B55;
    border-radius:10px;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background:#087F8C;
    color:#FFFFFF !important;
    border:1px solid #159AA5;
    border-radius:9px;
    font-weight:650;
    min-height:42px;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background:#0B9AA6;
    border-color:#27B6C0;
}

[data-testid="stDownloadButton"] button {
    background:#16243A;
    color:#E5EDF7 !important;
    border:1px solid #344966;
    border-radius:9px;
}

[data-testid="stForm"] {
    background:#111C30;
    border:1px solid #26364F;
    border-radius:12px;
    padding:16px;
}

.login-panel {
    background:#111C30;
    border:1px solid #2A3B55;
    border-radius:16px;
    padding:25px;
}

hr {
    border-color:#26364F !important;
}

a {
    color:#39C6D0 !important;
}
</style>
""", unsafe_allow_html=True)

px.defaults.template = "plotly_dark"

px.defaults.color_discrete_sequence = [
    "#20B8C4",
    "#688BE8",
    "#9B7AE8",
    "#E5A84B",
    "#50C89B"
]


# ============================================================
# 3. SUPABASE CONFIGURATION AND HTTP HELPERS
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

WORKPULSE_PUBLISHABLE_KEY = get_secret(
    "WORKPULSE_PUBLISHABLE_KEY"
)

WORKPULSE_FUNCTION_URL = get_secret(
    "WORKPULSE_FUNCTION_URL"
).rstrip("/")

WORKPULSE_ACCOUNT_FUNCTION_URL = get_secret(
    "WORKPULSE_ACCOUNT_FUNCTION_URL"
).rstrip("/")

if not WORKPULSE_FUNCTION_URL and WORKPULSE_URL:
    WORKPULSE_FUNCTION_URL = (
        WORKPULSE_URL + "/functions/v1/dynamic-task"
    )


def public_headers():
    return {
        "apikey": WORKPULSE_PUBLISHABLE_KEY,
        "Authorization": f"Bearer {WORKPULSE_PUBLISHABLE_KEY}",
        "Content-Type": "application/json"
    }


def authenticated_headers():
    token = st.session_state.get("access_token")

    if not token:
        raise RuntimeError(
            "Your session is not authenticated."
        )

    return {
        "apikey": WORKPULSE_PUBLISHABLE_KEY,
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }


def response_error(response, default):
    try:
        data = response.json()

        return (
            data.get("msg")
            or data.get("message")
            or data.get("error_description")
            or data.get("error")
            or default
        )

    except Exception:
        return response.text or default


def supabase_login(email, password):
    response = requests.post(
        f"{WORKPULSE_URL}/auth/v1/token",
        params={"grant_type": "password"},
        headers=public_headers(),
        json={
            "email": email,
            "password": password
        },
        timeout=25
    )

    if not response.ok:
        raise ValueError(
            response_error(response, "Login failed.")
        )

    return response.json()


def supabase_signup(email, password, full_name, requested_role):
    response = requests.post(
        f"{WORKPULSE_URL}/auth/v1/signup",
        params={"redirect_to": SIGNUP_REDIRECT_URL},
        headers=public_headers(),
        json={
            "email": email,
            "password": password,
            "data": {
                "full_name": full_name,
                "requested_role": requested_role
            }
        },
        timeout=25
    )

    if not response.ok:
        raise ValueError(
            response_error(response, "Sign-up failed.")
        )

    return response.json()


def supabase_send_password_recovery(email):
    email = email.strip()

    if not email or "@" not in email or " " in email:
        raise ValueError(
            "Please enter a valid registered email address."
        )

    response = requests.post(
        f"{WORKPULSE_URL}/auth/v1/recover",
        params={"redirect_to": PASSWORD_RESET_URL},
        headers=public_headers(),
        json={"email": email},
        timeout=25
    )

    if not response.ok:
        raise ValueError(
            response_error(
                response,
                "Unable to request password recovery."
            )
        )

    return True


def refresh_supabase_session(refresh_token):
    response = requests.post(
        f"{WORKPULSE_URL}/auth/v1/token",
        params={"grant_type": "refresh_token"},
        headers=public_headers(),
        json={"refresh_token": refresh_token},
        timeout=25
    )

    if not response.ok:
        raise ValueError(
            "Your login session has expired. Please sign in again."
        )

    return response.json()


def supabase_logout(access_token):
    try:
        requests.post(
            f"{WORKPULSE_URL}/auth/v1/logout",
            headers={
                "apikey": WORKPULSE_PUBLISHABLE_KEY,
                "Authorization": f"Bearer {access_token}"
            },
            timeout=10
        )

    except requests.RequestException:
        pass


def account_management(action, payload=None):
    if not WORKPULSE_ACCOUNT_FUNCTION_URL:
        raise RuntimeError(
            "WORKPULSE_ACCOUNT_FUNCTION_URL is missing "
            "from Streamlit Secrets."
        )

    body = {"action": action}

    if payload:
        body.update(payload)

    response = requests.post(
        WORKPULSE_ACCOUNT_FUNCTION_URL,
        headers=authenticated_headers(),
        json=body,
        timeout=30
    )

    if not response.ok:
        raise RuntimeError(
            f"{response.status_code}: "
            + str(
                response_error(
                    response,
                    "Account request failed."
                )
            )
        )

    result = response.json()

    if not result.get("success"):
        raise RuntimeError(
            result.get("error", "Account request failed.")
        )

    return result.get("data", {})


def supabase_rest_get(table, params):
    response = requests.get(
        f"{WORKPULSE_URL}/rest/v1/{table}",
        params=params,
        headers=authenticated_headers(),
        timeout=30
    )

    if not response.ok:
        raise RuntimeError(
            f"Could not read {table}: "
            + str(
                response_error(
                    response,
                    "Supabase query failed."
                )
            )
        )

    return response.json()


def supabase_rest_post(table, rows, prefer="return=representation"):
    response = requests.post(
        f"{WORKPULSE_URL}/rest/v1/{table}",
        headers={
            **authenticated_headers(),
            "Prefer": prefer
        },
        json=rows,
        timeout=30
    )

    if not response.ok:
        raise RuntimeError(
            f"Could not save {table}: "
            + str(
                response_error(
                    response,
                    "Supabase save failed."
                )
            )
        )

    if response.text.strip():
        try:
            return response.json()
        except Exception:
            return []

    return []


def supabase_rest_upsert(table, rows, on_conflict):
    response = requests.post(
        f"{WORKPULSE_URL}/rest/v1/{table}",
        params={"on_conflict": on_conflict},
        headers={
            **authenticated_headers(),
            "Prefer": "resolution=merge-duplicates,return=representation"
        },
        json=rows,
        timeout=30
    )

    if not response.ok:
        raise RuntimeError(
            f"Could not update {table}: "
            + str(
                response_error(
                    response,
                    "Supabase upsert failed."
                )
            )
        )

    return response.json() if response.text.strip() else []


# ============================================================
# 4. SESSION INITIALIZATION
# ============================================================

SESSION_DEFAULTS = {
    "logged_in": False,
    "role": None,
    "employee_id": None,
    "user_email": None,
    "user_id": None,
    "organization_id": None,
    "company_name": None,
    "access_token": None,
    "refresh_token": None,
    "token_expires_at": 0,
    "employee_camera_data": None,
    "hr_camera_data": None,
    "camera_sessions": [],
    "account_registered": False,
    "requested_role": "hr_admin",
    "signup_name": "",
    "last_result": None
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
        "WORKPULSE_URL and WORKPULSE_PUBLISHABLE_KEY "
        "in Streamlit Secrets."
    )
    st.stop()


if not WORKPULSE_ACCOUNT_FUNCTION_URL:
    st.error(
        "Account management is not configured. Add "
        "WORKPULSE_ACCOUNT_FUNCTION_URL to Streamlit Secrets."
    )
    st.stop()


# ============================================================
# 5. AUTHENTICATION, SIGN-UP AND ACCOUNT SETUP
# ============================================================

def store_auth_session(auth, account=None):
    user = auth.get("user") or {}

    if not user.get("id") or not auth.get("access_token"):
        raise ValueError(
            "Supabase did not return a complete login session."
        )

    st.session_state.logged_in = True
    st.session_state.user_id = user["id"]
    st.session_state.user_email = user.get("email")
    st.session_state.access_token = auth["access_token"]
    st.session_state.refresh_token = auth.get("refresh_token")

    st.session_state.token_expires_at = (
        time.time() + int(auth.get("expires_in", 3600))
    )

    metadata = user.get("user_metadata") or {}

    st.session_state.requested_role = metadata.get(
        "requested_role",
        "hr_admin"
    )

    st.session_state.signup_name = metadata.get(
        "full_name",
        ""
    )

    if account and account.get("registered"):
        st.session_state.account_registered = True
        st.session_state.role = account.get("role")
        st.session_state.employee_id = account.get("employee_id")
        st.session_state.organization_id = account.get("organization_id")
        st.session_state.company_name = account.get("company_name")

    else:
        st.session_state.account_registered = False
        st.session_state.role = None
        st.session_state.employee_id = None
        st.session_state.organization_id = None
        st.session_state.company_name = None


def load_my_account():
    return account_management("my-account")


if not st.session_state.logged_in:

    st.markdown("""
    <div style="text-align:center;padding-top:35px;">
        <div style="font-size:44px;">◈</div>
        <h1 style="color:#F1F5F9;font-size:38px;">WorkPulse AI</h1>
        <p style="color:#94A9C4;">
            Employee Productivity & Workload Intelligence
        </p>
    </div>
    """, unsafe_allow_html=True)

    _, center, _ = st.columns([1, 1.2, 1])

    with center:

        login_tab, signup_tab = st.tabs(
            ["Sign In", "Create Account"]
        )

        with login_tab:

            st.markdown(
                '<div class="login-panel">',
                unsafe_allow_html=True
            )

            st.subheader("Welcome Back")

            with st.form("supabase_login_form"):

                login_email = st.text_input(
                    "Email address",
                    placeholder="Enter your email"
                )

                login_password = st.text_input(
                    "Password",
                    type="password",
                    placeholder="Enter your password"
                )

                login_submitted = st.form_submit_button(
                    "Sign In",
                    use_container_width=True
                )

            st.markdown("</div>", unsafe_allow_html=True)

            if login_submitted:

                if not login_email.strip() or not login_password:
                    st.error(
                        "Enter your email and password."
                    )

                else:
                    try:
                        auth = supabase_login(
                            login_email.strip(),
                            login_password
                        )

                        store_auth_session(auth)

                        account = load_my_account()

                        if account.get("registered"):
                            store_auth_session(auth, account)

                        st.rerun()

                    except Exception as exc:
                        st.error(str(exc))

            with st.expander("Forgot Password?"):

                with st.form("password_recovery_form"):

                    recovery_email = st.text_input(
                        "Registered Email Address",
                        placeholder="Enter your registered email"
                    )

                    recovery_submit = st.form_submit_button(
                        "Send Password Reset Link",
                        use_container_width=True
                    )

                if recovery_submit:

                    try:
                        supabase_send_password_recovery(
                            recovery_email
                        )

                        st.success(
                            "If an account exists for this email, "
                            "a password recovery email has been requested. "
                            "Check inbox and spam folders."
                        )

                    except Exception as exc:
                        st.error(str(exc))

        with signup_tab:

            st.markdown(
                '<div class="login-panel">',
                unsafe_allow_html=True
            )

            st.subheader("Create your WorkPulse account")

            st.caption(
                "Verify your email before signing in. Choosing a role "
                "here does not grant permissions; WorkPulse assigns "
                "access only after the company or invitation setup "
                "is completed."
            )

            with st.form("public_signup_form"):

                signup_name = st.text_input(
                    "Full name",
                    placeholder="Enter your full name"
                )

                signup_email = st.text_input(
                    "Email address",
                    placeholder="Enter your email"
                )

                signup_password = st.text_input(
                    "Create password",
                    type="password"
                )

                signup_password_confirm = st.text_input(
                    "Confirm password",
                    type="password"
                )

                requested_role = st.selectbox(
                    "I am registering as",
                    ["HR / Company Admin", "Employee"]
                )

                signup_submit = st.form_submit_button(
                    "Create Account",
                    use_container_width=True
                )

            if signup_submit:

                if not signup_name.strip():
                    st.error("Enter your full name.")

                elif (
                    not signup_email.strip()
                    or "@" not in signup_email
                ):
                    st.error("Enter a valid email address.")

                elif len(signup_password) < 8:
                    st.error(
                        "Password must contain at least 8 characters."
                    )

                elif signup_password != signup_password_confirm:
                    st.error("Passwords do not match.")

                else:
                    try:
                        role_value = (
                            "hr_admin"
                            if requested_role == "HR / Company Admin"
                            else "employee"
                        )

                        supabase_signup(
                            signup_email.strip(),
                            signup_password,
                            signup_name.strip(),
                            role_value
                        )

                        st.success(
                            "Account created. Supabase requires email "
                            "verification before first sign-in. Open "
                            "the verification email, confirm your "
                            "address, then return to the Sign In tab."
                        )

                    except Exception as exc:
                        st.error(str(exc))

            st.markdown("</div>", unsafe_allow_html=True)

    st.stop()


# ============================================================
# 6. REFRESH SESSION AND VERIFY ACCOUNT WITH BACKEND
# ============================================================

try:

    if time.time() >= st.session_state.token_expires_at - 90:

        refreshed = refresh_supabase_session(
            st.session_state.refresh_token
        )

        st.session_state.access_token = refreshed["access_token"]
        st.session_state.refresh_token = refreshed["refresh_token"]

        st.session_state.token_expires_at = (
            time.time() + int(refreshed.get("expires_in", 3600))
        )

    account = load_my_account()

    if account.get("registered"):

        st.session_state.account_registered = True
        st.session_state.role = account.get("role")
        st.session_state.employee_id = account.get("employee_id")
        st.session_state.organization_id = account.get("organization_id")
        st.session_state.company_name = account.get("company_name")

        if st.session_state.role not in ("hr_admin", "employee"):
            raise ValueError(
                "Your WorkPulse account role is not authorized."
            )

        if (
            st.session_state.role == "employee"
            and not st.session_state.employee_id
        ):
            raise ValueError(
                "Your employee account has no Employee ID."
            )

        if not st.session_state.organization_id:
            raise ValueError(
                "Your account has no company assignment."
            )

    else:

        st.session_state.account_registered = False
        st.session_state.role = None
        st.session_state.employee_id = None
        st.session_state.organization_id = None
        st.session_state.company_name = None

except Exception as exc:

    clear_login_session()

    st.warning(
        "Your session could not be verified. Please sign in again. "
        + str(exc)
    )

    st.rerun()


# ============================================================
# 7. FIRST-TIME COMPANY / EMPLOYEE ONBOARDING
# ============================================================

if not st.session_state.account_registered:

    st.markdown(
        "<div class='main-title'>Complete WorkPulse Setup</div>",
        unsafe_allow_html=True
    )

    st.write(
        "Your email is verified. Complete the next step "
        "to activate access."
    )

    suggested = (
        "HR / Company Admin"
        if st.session_state.requested_role == "hr_admin"
        else "Employee"
    )

    setup_role = st.radio(
        "Choose your account type",
        ["HR / Company Admin", "Employee"],
        index=0 if suggested == "HR / Company Admin" else 1
    )

    if setup_role == "HR / Company Admin":

        st.subheader("Create your company")

        company_name = st.text_input(
            "Company name",
            placeholder="Enter your organization name"
        )

        st.caption(
            "You will become the first HR administrator of this company. "
            "This creates a separate organization; it does not give "
            "access to other companies."
        )

        if st.button(
            "Create Company & Open HR Dashboard",
            type="primary"
        ):

            if not company_name.strip():
                st.error("Enter your company name.")

            else:
                try:

                    account_management(
                        "create-company",
                        {"company_name": company_name.strip()}
                    )

                    st.success(
                        "Company created and HR access assigned."
                    )

                    st.rerun()

                except Exception as exc:
                    st.error(str(exc))

    else:

        st.subheader("Join your company")

        invite_code = st.text_input(
            "HR invitation code",
            placeholder="Paste the invitation code from your HR"
        )

        st.caption(
            "Ask your company's HR administrator for an active "
            "invitation code. Your verified email is matched to "
            "the employee directory when an existing email entry "
            "is available."
        )

        if st.button(
            "Join Company & Open Employee Portal",
            type="primary"
        ):

            if not invite_code.strip():
                st.error("Enter the invitation code.")

            else:
                try:

                    account_management(
                        "join-company",
                        {"invite_code": invite_code.strip()}
                    )

                    st.success(
                        "You have joined your company."
                    )

                    st.rerun()

                except Exception as exc:
                    st.error(str(exc))

    if st.button("Sign Out"):

        token = st.session_state.access_token

        supabase_logout(token)

        clear_login_session()

        st.rerun()

    st.stop()


# ============================================================
# 8. MULTI-COMPANY MONITORING REQUESTS
# ============================================================

def monitoring_is_enabled():
    """
    Monitoring is available to authenticated users with
    a registered organization account.

    Backend authorization remains responsible for verifying
    the user's role and organization membership.
    """

    return bool(
        st.session_state.get("logged_in")
        and st.session_state.get("account_registered")
        and st.session_state.get("organization_id")
    )


def authenticated_function_headers():
    return authenticated_headers()


def function_get(action, params=None):

    if not monitoring_is_enabled():
        raise RuntimeError(
            "Please sign in with a registered company account."
        )

    if not WORKPULSE_FUNCTION_URL:
        raise RuntimeError(
            "WorkPulse monitoring function URL is not configured."
        )

    response = requests.get(
        WORKPULSE_FUNCTION_URL,
        params={
            "action": action,
            **(params or {})
        },
        headers=authenticated_function_headers(),
        timeout=25
    )

    if not response.ok:
        raise RuntimeError(
            f"{response.status_code}: "
            + str(
                response_error(
                    response,
                    "Monitoring request failed."
                )
            )
        )

    return response.json()


def function_post(action, payload):

    if not monitoring_is_enabled():
        raise RuntimeError(
            "Please sign in with a registered company account."
        )

    if not WORKPULSE_FUNCTION_URL:
        raise RuntimeError(
            "WorkPulse monitoring function URL is not configured."
        )

    response = requests.post(
        WORKPULSE_FUNCTION_URL,
        params={"action": action},
        headers=authenticated_function_headers(),
        json=payload,
        timeout=25
    )

    if not response.ok:
        raise RuntimeError(
            f"{response.status_code}: "
            + str(
                response_error(
                    response,
                    "Monitoring request failed."
                )
            )
        )

    return response.json()
    
# ============================================================
# 9. LIVEKIT CAMERA COMPONENTS
# ============================================================

def render_livekit_publisher(camera_data):
    """
    Employee-side LiveKit publisher.
    The camera starts only after the employee clicks Start Camera.
    """

    config_json = json.dumps(camera_data)

    html_code = """
    <div id="employee-camera-container"
         style="background:#111827;padding:18px;border-radius:14px;
                border:1px solid #334155;color:#f8fafc;">
        <h3 style="margin-top:0;">Employee Camera</h3>

        <video id="local-video" autoplay playsinline muted
               style="width:100%;max-height:380px;background:#020617;
                      border-radius:10px;display:none;"></video>

        <p id="camera-status" style="color:#94a3b8;">
            Camera is off. Click Start Camera when you are ready.
        </p>

        <button id="start-camera"
                style="background:#0d9488;color:white;border:0;
                       padding:11px 18px;border-radius:8px;
                       cursor:pointer;margin-right:8px;">
            Start Camera
        </button>

        <button id="stop-camera"
                style="background:#dc2626;color:white;border:0;
                       padding:11px 18px;border-radius:8px;
                       cursor:pointer;">
            Stop Camera
        </button>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/livekit-client/dist/livekit-client.umd.min.js"></script>

    <script>
    (function() {
        const config = __CAMERA_CONFIG__;
        const status = document.getElementById("camera-status");
        const video = document.getElementById("local-video");
        const startButton = document.getElementById("start-camera");
        const stopButton = document.getElementById("stop-camera");

        let room = null;
        let localTrack = null;

        function setStatus(message) {
            status.textContent = message;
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

                video.srcObject = null;
                video.style.display = "none";
                setStatus("Camera stopped.");
            } catch (error) {
                setStatus("Camera stop error: " + error.message);
            }
        }

        startButton.addEventListener("click", async function() {
            try {
                if (!config.server_url || !config.token) {
                    setStatus("Camera session configuration is incomplete.");
                    return;
                }

                startButton.disabled = true;
                setStatus("Requesting camera permission...");

                const LK = window.LivekitClient;

                if (!LK) {
                    throw new Error("LiveKit SDK could not be loaded.");
                }

                localTrack = await LK.createLocalVideoTrack();

                video.srcObject = new MediaStream([
                    localTrack.mediaStreamTrack
                ]);
                video.style.display = "block";

                room = new LK.Room();

                await room.connect(
                    config.server_url,
                    config.token
                );

                await room.localParticipant.publishTrack(localTrack);

                setStatus("Camera is active. You may stop it at any time.");
            } catch (error) {
                setStatus("Unable to start camera: " + error.message);

                if (localTrack) {
                    localTrack.stop();
                    localTrack = null;
                }

                if (room) {
                    await room.disconnect();
                    room = null;
                }

                video.srcObject = null;
                video.style.display = "none";
            } finally {
                startButton.disabled = false;
            }
        });

        stopButton.addEventListener("click", stopCamera);
    })();
    </script>
    """

    html_code = html_code.replace(
        "__CAMERA_CONFIG__",
        config_json
    )

    components.html(
        html_code,
        height=520,
        scrolling=False
    )


def render_livekit_viewer(camera_data):
    """
    HR-side LiveKit viewer.
    Connects only to the authorized employee camera session.
    """

    config_json = json.dumps(camera_data)

    html_code = """
    <div style="background:#111827;padding:18px;border-radius:14px;
                border:1px solid #334155;color:#f8fafc;">
        <h3 style="margin-top:0;">Employee Live Camera</h3>

        <video id="remote-video" autoplay playsinline
               style="width:100%;max-height:450px;background:#020617;
                      border-radius:10px;"></video>

        <p id="viewer-status" style="color:#94a3b8;">
            Connecting to the consented camera session...
        </p>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/livekit-client/dist/livekit-client.umd.min.js"></script>

    <script>
    (function() {
        const config = __CAMERA_CONFIG__;
        const video = document.getElementById("remote-video");
        const status = document.getElementById("viewer-status");

        async function connectViewer() {
            try {
                const LK = window.LivekitClient;

                if (!LK) {
                    throw new Error("LiveKit SDK could not be loaded.");
                }

                if (!config.server_url || !config.token) {
                    throw new Error("Camera session information is missing.");
                }

                const room = new LK.Room();

                room.on(
                    LK.RoomEvent.TrackSubscribed,
                    function(track) {
                        if (track.kind === LK.Track.Kind.Video) {
                            track.attach(video);
                            status.textContent =
                                "Connected to employee camera.";
                        }
                    }
                );

                room.on(
                    LK.RoomEvent.TrackUnsubscribed,
                    function(track) {
                        track.detach(video);
                    }
                );

                room.on(
                    LK.RoomEvent.Disconnected,
                    function() {
                        status.textContent =
                            "Camera session disconnected.";
                    }
                );

                await room.connect(
                    config.server_url,
                    config.token
                );

                status.textContent =
                    "Connected. Waiting for employee video...";
            } catch (error) {
                status.textContent =
                    "Unable to connect: " + error.message;
            }
        }

        connectViewer();
    })();
    </script>
    """

    html_code = html_code.replace(
        "__CAMERA_CONFIG__",
        config_json
    )

    components.html(
        html_code,
        height=560,
        scrolling=False
    )


# ============================================================
# 10. LOAD TRAINED AI MODELS
# ============================================================

@st.cache_resource
def load_models():
    """
    Load the trained performance and workload prediction models.
    """

    possible_paths = [
        PROJECT_PATH / "models" / "trained_model_artifacts.pkl",
        PROJECT_PATH / "trained_model_artifacts.pkl",
    ]

    model_path = None

    for path in possible_paths:
        if path.exists():
            model_path = path
            break

    if model_path is None:
        st.error(
            "Trained AI model file was not found. "
            "Please check the models folder in the repository."
        )
        st.stop()

    try:
        artifacts = joblib.load(model_path)

        performance_model = artifacts["performance_model"]
        workload_model = artifacts["workload_model"]

        performance_preprocessor = artifacts.get(
            "performance_preprocessor"
        )

        workload_preprocessor = artifacts.get(
            "workload_preprocessor"
        )

        cluster_mapping = artifacts.get(
            "cluster_mapping",
            {}
        )

        feature_columns = artifacts.get(
            "feature_columns",
            []
        )

        return (
            performance_model,
            workload_model,
            performance_preprocessor,
            workload_preprocessor,
            cluster_mapping,
            feature_columns
        )

    except Exception as error:
        st.error(
            f"Unable to load trained AI models: {error}"
        )
        st.stop()


(
    performance_model,
    workload_model,
    performance_preprocessor,
    workload_preprocessor,
    cluster_mapping,
    feature_columns
) = load_models()


# ============================================================
# 11. COMPANY-SCOPED EMPLOYEE DATA
# ============================================================

def normalize_evaluation_rows(
    directory_rows,
    evaluation_rows
):
    """
    Combine employee directory details with evaluation records.
    Only records returned by the organization-scoped database
    queries are included.
    """

    directory_map = {}

    for employee in directory_rows or []:
        employee_id = str(
            employee.get("employee_id", "")
        ).strip()

        if employee_id:
            directory_map[employee_id] = employee

    normalized_records = []

    for evaluation in evaluation_rows or []:
        employee_id = str(
            evaluation.get("employee_id", "")
        ).strip()

        if not employee_id:
            continue

        directory_record = directory_map.get(
            employee_id,
            {}
        )

        evaluation_data = evaluation.get(
            "evaluation_data",
            {}
        )

        if isinstance(evaluation_data, str):
            try:
                evaluation_data = json.loads(
                    evaluation_data
                )
            except Exception:
                evaluation_data = {}

        if not isinstance(evaluation_data, dict):
            evaluation_data = {}

        record = {
            **directory_record,
            **evaluation_data
        }

        record["employee_id"] = employee_id

        record["employee_name"] = (
            evaluation.get("employee_name")
            or directory_record.get("full_name")
            or evaluation_data.get("employee_name")
            or "Unknown"
        )

        record["email"] = (
            directory_record.get("email")
            or evaluation_data.get("email")
            or ""
        )

        record["organization_id"] = (
            evaluation.get("organization_id")
            or directory_record.get("organization_id")
        )

        record["created_at"] = evaluation.get(
            "created_at"
        )

        normalized_records.append(record)

    return normalized_records


@st.cache_data(ttl=20, show_spinner=False)
def _load_org_employee_data(
    org_id,
    user_id,
    employee_id,
    access_token
):
    """
    Load employees and evaluations for the signed-in organization.

    Employee accounts receive only their own records.
    HR accounts receive records belonging to their organization.
    """

    if not org_id or not access_token:
        raise RuntimeError(
            "Organization or authentication information is missing."
        )

    headers = {
        "apikey": WORKPULSE_PUBLISHABLE_KEY,
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json"
    }

    directory_url = (
        f"{WORKPULSE_URL}/rest/v1/organization_employees"
    )

    evaluation_url = (
        f"{WORKPULSE_URL}/rest/v1/employee_evaluations"
    )

    common_params = {
        "organization_id": f"eq.{org_id}",
        "select": "*"
    }

    if employee_id:
        directory_params = {
            **common_params,
            "employee_id": f"eq.{employee_id}"
        }

        evaluation_params = {
            **common_params,
            "employee_id": f"eq.{employee_id}",
            "order": "created_at.desc"
        }
    else:
        directory_params = common_params

        evaluation_params = {
            **common_params,
            "order": "created_at.desc"
        }

    directory_response = requests.get(
        directory_url,
        headers=headers,
        params=directory_params,
        timeout=25
    )

    if not directory_response.ok:
        raise RuntimeError(
            "Unable to load company employee directory: "
            + str(response_error(
                directory_response,
                "Employee directory request failed."
            ))
        )

    evaluation_response = requests.get(
        evaluation_url,
        headers=headers,
        params=evaluation_params,
        timeout=25
    )

    if not evaluation_response.ok:
        raise RuntimeError(
            "Unable to load company evaluations: "
            + str(response_error(
                evaluation_response,
                "Employee evaluation request failed."
            ))
        )

    directory_rows = directory_response.json()
    evaluation_rows = evaluation_response.json()

    return normalize_evaluation_rows(
        directory_rows,
        evaluation_rows
    )


def get_employees(force=False):
    """
    Get the current user's organization-scoped employee data.
    """

    if not st.session_state.get("logged_in"):
        return pd.DataFrame()

    organization_id = st.session_state.get(
        "organization_id"
    )

    access_token = st.session_state.get(
        "access_token"
    )

    user_id = st.session_state.get(
        "user_id"
    )

    employee_id = st.session_state.get(
        "employee_id"
    )

    if not organization_id:
        return pd.DataFrame()

    if not access_token:
        return pd.DataFrame()

    if force:
        _load_org_employee_data.clear()

    records = _load_org_employee_data(
        organization_id,
        user_id,
        employee_id,
        access_token
    )

    return pd.DataFrame(records)


def save_employee(record, employee_email):
    """
    Save employee directory and evaluation information
    under the currently authenticated organization.
    """

    organization_id = st.session_state.get(
        "organization_id"
    )

    access_token = st.session_state.get(
        "access_token"
    )

    user_id = st.session_state.get(
        "user_id"
    )

    if not organization_id or not access_token:
        raise RuntimeError(
            "Please sign in to a registered company account."
        )

    headers = {
        "apikey": WORKPULSE_PUBLISHABLE_KEY,
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
        "Prefer": "resolution=merge-duplicates,return=representation"
    }

    employee_id = str(
        record.get("employee_id", "")
    ).strip()

    if not employee_id:
        raise ValueError("Employee ID is required.")

    directory_payload = {
        "organization_id": organization_id,
        "employee_id": employee_id,
        "full_name": record.get(
            "employee_name",
            ""
        ),
        "email": employee_email,
        "status": "active"
    }

    directory_response = requests.post(
        (
            f"{WORKPULSE_URL}/rest/v1/"
            "organization_employees"
        ),
        headers=headers,
        params={
            "on_conflict": "organization_id,employee_id"
        },
        json=directory_payload,
        timeout=25
    )

    if not directory_response.ok:
        raise RuntimeError(
            "Unable to save employee directory record: "
            + str(response_error(
                directory_response,
                "Employee save failed."
            ))
        )

    evaluation_payload = {
        "organization_id": organization_id,
        "employee_id": employee_id,
        "employee_name": record.get(
            "employee_name",
            ""
        ),
        "evaluation_data": record,
        "created_by": user_id
    }

    evaluation_response = requests.post(
        (
            f"{WORKPULSE_URL}/rest/v1/"
            "employee_evaluations"
        ),
        headers=headers,
        json=evaluation_payload,
        timeout=25
    )

    if not evaluation_response.ok:
        raise RuntimeError(
            "Employee directory was saved, but evaluation "
            "could not be saved: "
            + str(response_error(
                evaluation_response,
                "Evaluation save failed."
            ))
        )

    _load_org_employee_data.clear()

    return True


# ============================================================
# 12. AI EMPLOYEE PREDICTION
# ============================================================

def predict_employee(record):
    """
    Generate employee performance and workload predictions
    using the trained AI models.
    """

    try:
        experience = float(
            record.get("experience", 0)
        )

        tasks_assigned = max(
            float(record.get("tasks_assigned", 0)),
            1
        )

        tasks_completed = float(
            record.get("tasks_completed", 0)
        )

        attendance = float(
            record.get("attendance", 0)
        )

        working_hours = float(
            record.get("working_hours", 8)
        )

        accuracy = float(
            record.get("accuracy", 0)
        )

        deadline_success = float(
            record.get("deadline_success", 0)
        )

        overtime = float(
            record.get("overtime", 0)
        )

        task_complexity = float(
            record.get("task_complexity", 1)
        )

        completion_rate = (
            tasks_completed / tasks_assigned
        ) * 100

        working_hour_deviation = abs(
            working_hours - 8
        )

        overtime_ratio = (
            overtime / max(working_hours, 1)
        )

        experience_level = (
            0 if experience < 2
            else 1 if experience < 5
            else 2
        )

        feature_values = {
            "experience": experience,
            "experience_level": experience_level,
            "tasks_assigned": tasks_assigned,
            "tasks_completed": tasks_completed,
            "completion_rate": completion_rate,
            "attendance": attendance,
            "working_hours": working_hours,
            "working_hour_deviation": working_hour_deviation,
            "accuracy": accuracy,
            "deadline_success": deadline_success,
            "overtime": overtime,
            "overtime_ratio": overtime_ratio,
            "task_complexity": task_complexity
        }

        if feature_columns:
            model_input = pd.DataFrame(
                [{
                    column: feature_values.get(column, 0)
                    for column in feature_columns
                }]
            )
        else:
            model_input = pd.DataFrame(
                [feature_values]
            )

        performance_input = model_input.copy()
        workload_input = model_input.copy()

        if performance_preprocessor is not None:
            performance_input = (
                performance_preprocessor.transform(
                    performance_input
                )
            )

        if workload_preprocessor is not None:
            workload_input = (
                workload_preprocessor.transform(
                    workload_input
                )
            )

        performance_prediction = (
            performance_model.predict(
                performance_input
            )[0]
        )

        workload_prediction = (
            workload_model.predict(
                workload_input
            )[0]
        )

        try:
            performance_score = float(
                performance_prediction
            )
        except (TypeError, ValueError):
            performance_score = 0.0

        try:
            workload_cluster = int(
                workload_prediction
            )
        except (TypeError, ValueError):
            workload_cluster = 0

        workload_category = cluster_mapping.get(
            workload_cluster,
            cluster_mapping.get(
                str(workload_cluster),
                f"Cluster {workload_cluster}"
            )
        )

        productivity_score = float(
            np.clip(completion_rate, 0, 100)
        )

        workload_score = float(
            np.clip(
                (
                    (working_hours / 8) * 35
                    + overtime_ratio * 25
                    + task_complexity * 20
                    + (100 - completion_rate) * 0.20
                ),
                0,
                100
            )
        )

        record.update({
            "completion_rate": round(
                completion_rate,
                2
            ),
            "performance_score": round(
                performance_score,
                2
            ),
            "workload_cluster": workload_cluster,
            "workload_category": str(
                workload_category
            ),
            "productivity_score": round(
                productivity_score,
                2
            ),
            "workload_score": round(
                workload_score,
                2
            ),
            "experience_level": experience_level,
            "working_hour_deviation": round(
                working_hour_deviation,
                2
            ),
            "overtime_ratio": round(
                overtime_ratio,
                3
            )
        })

        return record

    except Exception as error:
        raise RuntimeError(
            f"AI prediction failed: {error}"
        )


# ============================================================
# 13. SIDEBAR NAVIGATION AND LOGOUT
# ============================================================

if not st.session_state.get("logged_in"):
    st.error(
        "Your session has expired. Please sign in again."
    )
    st.stop()


user_role = st.session_state.get(
    "user_role",
    "employee"
)

user_email = st.session_state.get(
    "user_email",
    ""
)

company_name = st.session_state.get(
    "company_name",
    "Registered Organization"
)

employee_id = st.session_state.get(
    "employee_id",
    ""
)


with st.sidebar:
    st.markdown(
        """
        <div style="padding:12px 4px 18px 4px;">
            <h2 style="color:#2dd4bf;margin-bottom:0;">
                WorkPulse AI
            </h2>
            <p style="color:#94a3b8;margin-top:4px;">
                Intelligent Workforce Analytics
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### Account Information")

    st.caption(f"Email: {user_email}")
    st.caption(f"Company: {company_name}")
    st.caption(f"Role: {user_role}")

    if employee_id:
        st.caption(f"Employee ID: {employee_id}")

    st.divider()

    if user_role == "hr_admin":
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

    selected_page = st.radio(
        "Navigation",
        pages,
        key="workpulse_navigation"
    )

    st.divider()

    if st.button(
        "Logout",
        use_container_width=True,
        type="secondary"
    ):
        try:
            if monitoring_is_enabled():
                if user_role == "employee":
                    try:
                        function_post(
                            "camera-employee-stop",
                            {}
                        )
                    except Exception:
                        pass

            if WORKPULSE_URL and access_token:
                requests.post(
                    f"{WORKPULSE_URL}/auth/v1/logout",
                    headers={
                        "apikey": WORKPULSE_PUBLISHABLE_KEY,
                        "Authorization": (
                            f"Bearer {access_token}"
                        )
                    },
                    timeout=10
                )

        except Exception:
            pass

        for key in list(st.session_state.keys()):
            del st.session_state[key]

        st.rerun()


# ============================================================
# END OF PART 2
# ============================================================

# ============================================================
# 14. HR DASHBOARD
# ============================================================

if selected_page == "HR Dashboard":

    st.title("HR Dashboard")

    st.caption(
        f"Organization: {company_name}"
    )

    st.markdown(
        "Overview of employee performance, productivity "
        "and workload."
    )

    if employees.empty:
        st.info(
            "No employee evaluation records are available yet. "
            "Use Add Employee to create the first evaluation."
        )
        st.stop()

    total_employees = len(
        employees["employee_id"].dropna().unique()
    )

    average_performance = (
        pd.to_numeric(
            employees.get(
                "performance_score",
                pd.Series(dtype=float)
            ),
            errors="coerce"
        ).mean()
    )

    average_productivity = (
        pd.to_numeric(
            employees.get(
                "productivity_score",
                pd.Series(dtype=float)
            ),
            errors="coerce"
        ).mean()
    )

    average_workload = (
        pd.to_numeric(
            employees.get(
                "workload_score",
                pd.Series(dtype=float)
            ),
            errors="coerce"
        ).mean()
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Employees",
        total_employees
    )

    col2.metric(
        "Average Performance",
        (
            f"{average_performance:.1f}"
            if pd.notna(average_performance)
            else "N/A"
        )
    )

    col3.metric(
        "Average Productivity",
        (
            f"{average_productivity:.1f}%"
            if pd.notna(average_productivity)
            else "N/A"
        )
    )

    col4.metric(
        "Average Workload",
        (
            f"{average_workload:.1f}"
            if pd.notna(average_workload)
            else "N/A"
        )
    )

    st.divider()

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.subheader("Performance Distribution")

        if "performance_score" in employees.columns:
            performance_chart = employees.copy()

            performance_chart[
                "performance_score"
            ] = pd.to_numeric(
                performance_chart["performance_score"],
                errors="coerce"
            )

            performance_chart = performance_chart.dropna(
                subset=["performance_score"]
            )

            if not performance_chart.empty:
                fig = px.histogram(
                    performance_chart,
                    x="performance_score",
                    nbins=10,
                    title="Employee Performance Scores",
                    labels={
                        "performance_score": "Performance Score"
                    }
                )

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )
            else:
                st.info("No performance scores available.")

    with chart_col2:
        st.subheader("Workload Distribution")

        if "workload_category" in employees.columns:
            workload_chart = (
                employees["workload_category"]
                .fillna("Unknown")
                .value_counts()
                .reset_index()
            )

            workload_chart.columns = [
                "Workload Category",
                "Employee Count"
            ]

            if not workload_chart.empty:
                fig = px.pie(
                    workload_chart,
                    names="Workload Category",
                    values="Employee Count",
                    title="Employee Workload Categories",
                    hole=0.45
                )

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )
            else:
                st.info("No workload information available.")

    st.divider()

    st.subheader("Department Productivity")

    if (
        "department" in employees.columns
        and "productivity_score" in employees.columns
    ):
        department_data = employees.copy()

        department_data[
            "productivity_score"
        ] = pd.to_numeric(
            department_data["productivity_score"],
            errors="coerce"
        )

        department_data = (
            department_data.groupby(
                "department",
                dropna=False
            )["productivity_score"]
            .mean()
            .reset_index()
        )

        department_data["department"] = (
            department_data["department"]
            .fillna("Not specified")
        )

        fig = px.bar(
            department_data,
            x="department",
            y="productivity_score",
            title="Average Productivity by Department",
            labels={
                "department": "Department",
                "productivity_score": "Average Productivity"
            }
        )

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    st.subheader("Recent Employee Evaluations")

    display_columns = [
        column
        for column in [
            "employee_id",
            "employee_name",
            "department",
            "job_role",
            "performance_score",
            "productivity_score",
            "workload_category"
        ]
        if column in employees.columns
    ]

    st.dataframe(
        employees[display_columns].tail(10),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 15. ADD EMPLOYEE
# ============================================================

elif selected_page == "Add Employee":

    st.title("Add Employee")

    st.caption(
        "Create an employee evaluation for your organization."
    )

    with st.form("add_employee_form"):

        st.subheader("Employee Information")

        col1, col2 = st.columns(2)

        with col1:
            new_employee_id = st.text_input(
                "Employee ID",
                placeholder="EMP001"
            )

            employee_name = st.text_input(
                "Employee Full Name"
            )

            employee_email = st.text_input(
                "Employee Email"
            )

            department = st.text_input(
                "Department"
            )

        with col2:
            job_role = st.text_input(
                "Job Role"
            )

            experience = st.number_input(
                "Experience (Years)",
                min_value=0.0,
                max_value=50.0,
                value=1.0,
                step=0.5
            )

            evaluation_days = st.number_input(
                "Evaluation Period (Days)",
                min_value=1,
                max_value=365,
                value=30
            )

        st.divider()

        st.subheader("Work Performance Information")

        col3, col4 = st.columns(2)

        with col3:
            tasks_assigned = st.number_input(
                "Tasks Assigned",
                min_value=1,
                max_value=10000,
                value=20
            )

            tasks_completed = st.number_input(
                "Tasks Completed",
                min_value=0,
                max_value=10000,
                value=18
            )

            attendance = st.number_input(
                "Attendance (%)",
                min_value=0.0,
                max_value=100.0,
                value=95.0
            )

            working_hours = st.number_input(
                "Average Working Hours per Day",
                min_value=0.0,
                max_value=24.0,
                value=8.0
            )

        with col4:
            accuracy = st.number_input(
                "Work Accuracy (%)",
                min_value=0.0,
                max_value=100.0,
                value=90.0
            )

            deadline_success = st.number_input(
                "Deadline Success (%)",
                min_value=0.0,
                max_value=100.0,
                value=90.0
            )

            overtime = st.number_input(
                "Overtime Hours per Day",
                min_value=0.0,
                max_value=16.0,
                value=0.0
            )

            task_complexity = st.number_input(
                "Task Complexity",
                min_value=1.0,
                max_value=10.0,
                value=5.0,
                step=0.5
            )

        submitted = st.form_submit_button(
            "Generate AI Evaluation",
            use_container_width=True
        )

    if submitted:

        if not new_employee_id.strip():
            st.error("Please enter an Employee ID.")

        elif not employee_name.strip():
            st.error("Please enter the employee name.")

        elif not employee_email.strip():
            st.error("Please enter the employee email.")

        elif "@" not in employee_email or "." not in employee_email:
            st.error("Please enter a valid email address.")

        elif tasks_completed > tasks_assigned:
            st.error(
                "Tasks completed cannot exceed tasks assigned."
            )

        elif (
            not employees.empty
            and "employee_id" in employees.columns
            and new_employee_id.strip().lower()
            in employees["employee_id"]
                .astype(str)
                .str.strip()
                .str.lower()
                .values
        ):
            st.error(
                "This employee ID already exists in your organization."
            )

        else:

            employee_record = {
                "employee_id": new_employee_id.strip(),
                "employee_name": employee_name.strip(),
                "email": employee_email.strip(),
                "department": department.strip(),
                "job_role": job_role.strip(),
                "experience": experience,
                "evaluation_days": evaluation_days,
                "tasks_assigned": tasks_assigned,
                "tasks_completed": tasks_completed,
                "attendance": attendance,
                "working_hours": working_hours,
                "accuracy": accuracy,
                "deadline_success": deadline_success,
                "overtime": overtime,
                "task_complexity": task_complexity
            }

            try:
                with st.spinner(
                    "Generating AI predictions..."
                ):
                    evaluated_record = predict_employee(
                        employee_record
                    )

                save_employee(
                    evaluated_record,
                    employee_email.strip()
                )

                st.success(
                    "Employee evaluation saved successfully."
                )

                st.subheader("AI Evaluation Results")

                result_col1, result_col2, result_col3 = (
                    st.columns(3)
                )

                result_col1.metric(
                    "Performance Score",
                    f"{evaluated_record['performance_score']:.2f}"
                )

                result_col2.metric(
                    "Productivity",
                    f"{evaluated_record['productivity_score']:.2f}%"
                )

                result_col3.metric(
                    "Workload",
                    evaluated_record["workload_category"]
                )

                st.info(
                    "AI predictions are advisory. "
                    "HR must review results before making decisions."
                )

                st.rerun()

            except Exception as error:
                st.error(
                    f"Unable to save employee evaluation: {error}"
                )


# ============================================================
# 16. EMPLOYEE DIRECTORY
# ============================================================

elif selected_page == "Employee Directory":

    st.title("Employee Directory")

    st.caption(
        "View employees registered under your organization."
    )

    if employees.empty:
        st.info(
            "No employee records are available yet."
        )
        st.stop()

    search_term = st.text_input(
        "Search by Employee ID or Name",
        placeholder="Enter employee ID or employee name"
    )

    directory_view = employees.copy()

    if search_term.strip():
        search_value = search_term.strip().lower()

        directory_view = directory_view[
            directory_view["employee_id"]
            .astype(str)
            .str.lower()
            .str.contains(
                search_value,
                na=False
            )
            |
            directory_view["employee_name"]
            .astype(str)
            .str.lower()
            .str.contains(
                search_value,
                na=False
            )
        ]

    directory_columns = [
        column
        for column in [
            "employee_id",
            "employee_name",
            "email",
            "department",
            "job_role",
            "performance_score",
            "workload_category"
        ]
        if column in directory_view.columns
    ]

    st.dataframe(
        directory_view[directory_columns],
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Employee Profile")

    if not directory_view.empty:

        selected_employee_id = st.selectbox(
            "Select Employee",
            directory_view["employee_id"]
            .astype(str)
            .unique()
            .tolist()
        )

        selected_employee = directory_view[
            directory_view["employee_id"].astype(str)
            == str(selected_employee_id)
        ].iloc[0]

        profile_col1, profile_col2 = st.columns(2)

        with profile_col1:
            st.write(
                f"**Name:** {selected_employee.get('employee_name', 'N/A')}"
            )

            st.write(
                f"**Email:** {selected_employee.get('email', 'N/A')}"
            )

            st.write(
                f"**Department:** {selected_employee.get('department', 'N/A')}"
            )

        with profile_col2:
            st.write(
                f"**Job Role:** {selected_employee.get('job_role', 'N/A')}"
            )

            st.write(
                f"**Performance:** {selected_employee.get('performance_score', 'N/A')}"
            )

            st.write(
                f"**Workload:** {selected_employee.get('workload_category', 'N/A')}"
            )

        st.divider()

        st.subheader("Employee Account Invitation")

        st.caption(
            "Create an invitation so this employee can join "
            "your organization using their own account."
        )

        if st.button(
            "Create Employee Invitation",
            use_container_width=True
        ):

            try:
                invite_result = account_management(
                    "create-invite",
                    {
                        "employee_id": str(
                            selected_employee_id
                        ),
                        "employee_email": str(
                            selected_employee.get("email", "")
                        )
                    }
                )

                st.success(
                    "Employee invitation created."
                )

                invitation_code = (
                    invite_result.get("invite_code")
                    or invite_result.get("code")
                )

                if invitation_code:
                    st.code(
                        str(invitation_code),
                        language="text"
                    )

                st.caption(
                    "Share the invitation securely with the "
                    "intended employee."
                )

            except Exception as error:
                st.error(
                    f"Unable to create invitation: {error}"
                )

    else:
        st.warning(
            "No employees match your search."
        )


# ============================================================
# 17. AI ANALYSIS
# ============================================================

elif selected_page == "AI Analysis":

    st.title("AI Employee Analysis")

    st.caption(
        "AI-based employee performance and workload insights."
    )

    if employees.empty:
        st.info(
            "Add employee evaluation records to view AI analysis."
        )
        st.stop()

    selected_employee_id = st.selectbox(
        "Select Employee for AI Analysis",
        employees["employee_id"]
        .astype(str)
        .unique()
        .tolist(),
        key="ai_analysis_employee"
    )

    selected_employee = employees[
        employees["employee_id"].astype(str)
        == str(selected_employee_id)
    ].iloc[0]

    st.subheader(
        str(
            selected_employee.get(
                "employee_name",
                "Employee"
            )
        )
    )

    st.caption(
        f"Employee ID: {selected_employee_id}"
    )

    analysis_col1, analysis_col2, analysis_col3 = (
        st.columns(3)
    )

    analysis_col1.metric(
        "Performance Score",
        f"{float(selected_employee.get('performance_score', 0)):.2f}"
    )

    analysis_col2.metric(
        "Productivity Score",
        f"{float(selected_employee.get('productivity_score', 0)):.2f}%"
    )

    analysis_col3.metric(
        "Workload Score",
        f"{float(selected_employee.get('workload_score', 0)):.2f}"
    )

    st.divider()

    st.subheader("AI Workload Classification")

    st.info(
        f"Predicted Workload Category: "
        f"{selected_employee.get('workload_category', 'Unknown')}"
    )

    st.subheader("Performance Indicators")

    indicator_names = [
        "completion_rate",
        "attendance",
        "accuracy",
        "deadline_success",
        "productivity_score"
    ]

    indicator_values = []

    for indicator in indicator_names:
        try:
            value = float(
                selected_employee.get(indicator, 0)
            )
        except (TypeError, ValueError):
            value = 0.0

        indicator_values.append({
            "Indicator": indicator.replace(
                "_",
                " "
            ).title(),
            "Score": value
        })

    indicator_df = pd.DataFrame(
        indicator_values
    )

    fig = px.bar(
        indicator_df,
        x="Indicator",
        y="Score",
        title="Employee Performance Indicators",
        range_y=[0, 100]
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    st.subheader("Workload Factors")

    workload_factors = {
        "Working Hours": selected_employee.get(
            "working_hours",
            0
        ),
        "Overtime Hours": selected_employee.get(
            "overtime",
            0
        ),
        "Task Complexity": selected_employee.get(
            "task_complexity",
            0
        ),
        "Tasks Assigned": selected_employee.get(
            "tasks_assigned",
            0
        ),
        "Tasks Completed": selected_employee.get(
            "tasks_completed",
            0
        )
    }

    st.dataframe(
        pd.DataFrame(
            list(workload_factors.items()),
            columns=[
                "Factor",
                "Value"
            ]
        ),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "AI-generated results are decision-support information "
        "and must not be used as the sole basis for employment decisions."
    )


# ============================================================
# 18. EVALUATION REPORTS
# ============================================================

elif selected_page == "Evaluation Reports":

    st.title("Employee Evaluation Reports")

    st.caption(
        f"Evaluation reports for {company_name}"
    )

    if employees.empty:
        st.info(
            "No evaluation reports are available yet."
        )
        st.stop()

    report_columns = [
        column
        for column in [
            "employee_id",
            "employee_name",
            "department",
            "job_role",
            "experience",
            "tasks_assigned",
            "tasks_completed",
            "completion_rate",
            "performance_score",
            "productivity_score",
            "workload_score",
            "workload_category",
            "created_at"
        ]
        if column in employees.columns
    ]

    report_df = employees[report_columns].copy()

    st.subheader("Evaluation Summary")

    st.dataframe(
        report_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Download Evaluation Report")

    csv_data = report_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Company Evaluation CSV",
        data=csv_data,
        file_name="workpulse_employee_evaluation_report.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.caption(
        "This report contains records returned for your "
        "authenticated organization."
    )


# ============================================================
# END OF PART 3
# ============================================================

# ============================================================
# 19. LIVE MONITORING
# ============================================================

elif selected_page == "Live Monitoring":

    st.title("Live Employee Monitoring")

    st.caption(
        f"Organization: {company_name}"
    )

    st.info(
        "Live monitoring displays work-presence, application "
        "category usage, task activity and alerts for your "
        "authorized organization."
    )

    if st.button(
        "Refresh Monitoring Data",
        use_container_width=True
    ):

        try:
            with st.spinner(
                "Loading live monitoring information..."
            ):

                presence_data = function_get(
                    "hr-presence"
                ).get("employees", [])

                alert_data = function_get(
                    "hr-alerts"
                ).get("alerts", [])

                usage_data = function_get(
                    "hr-usage"
                ).get("usage", [])

                task_data = function_get(
                    "hr-tasks"
                ).get("tasks", [])

                st.session_state[
                    "workpulse_presence_data"
                ] = presence_data

                st.session_state[
                    "workpulse_alert_data"
                ] = alert_data

                st.session_state[
                    "workpulse_usage_data"
                ] = usage_data

                st.session_state[
                    "workpulse_task_data"
                ] = task_data

            st.success(
                "Monitoring information refreshed."
            )

        except Exception as error:
            st.error(
                f"Unable to refresh monitoring data: {error}"
            )

    presence_data = st.session_state.get(
        "workpulse_presence_data",
        []
    )

    alert_data = st.session_state.get(
        "workpulse_alert_data",
        []
    )

    usage_data = st.session_state.get(
        "workpulse_usage_data",
        []
    )

    task_data = st.session_state.get(
        "workpulse_task_data",
        []
    )

    presence_df = pd.DataFrame(
        presence_data
    )

    alerts_df = pd.DataFrame(
        alert_data
    )

    usage_df = pd.DataFrame(
        usage_data
    )

    tasks_df = pd.DataFrame(
        task_data
    )

    st.divider()

    st.subheader("Employee Presence")

    if not presence_df.empty:

        if (
            not employees.empty
            and "employee_id" in employees.columns
            and "employee_id" in presence_df.columns
        ):

            employee_names = (
                employees[
                    [
                        "employee_id",
                        "employee_name"
                    ]
                ]
                .drop_duplicates(
                    subset=["employee_id"]
                )
            )

            presence_df = presence_df.merge(
                employee_names,
                on="employee_id",
                how="left"
            )

        if "status" in presence_df.columns:

            status_values = (
                presence_df["status"]
                .astype(str)
                .str.lower()
            )

            active_count = int(
                status_values.isin(
                    ["active", "online"]
                ).sum()
            )

            idle_count = int(
                status_values.isin(
                    ["idle"]
                ).sum()
            )

            break_count = int(
                status_values.isin(
                    ["break"]
                ).sum()
            )

            presence_col1, presence_col2, presence_col3 = (
                st.columns(3)
            )

            presence_col1.metric(
                "Active Employees",
                active_count
            )

            presence_col2.metric(
                "Idle Employees",
                idle_count
            )

            presence_col3.metric(
                "On Break",
                break_count
            )

        st.dataframe(
            presence_df,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info(
            "No live presence information is available. "
            "Click Refresh Monitoring Data."
        )

    st.divider()

    st.subheader("Monitoring Alerts")

    if not alerts_df.empty:

        if "acknowledged" in alerts_df.columns:

            unacknowledged = alerts_df[
                alerts_df["acknowledged"]
                .astype(str)
                .str.lower()
                .isin(["false", "0", "none"])
            ]

        else:
            unacknowledged = alerts_df

        st.metric(
            "Unacknowledged Alerts",
            len(unacknowledged)
        )

        st.dataframe(
            alerts_df,
            use_container_width=True,
            hide_index=True
        )

        if not unacknowledged.empty:

            if "id" in unacknowledged.columns:

                alert_options = (
                    unacknowledged["id"]
                    .astype(str)
                    .tolist()
                )

                selected_alert_id = st.selectbox(
                    "Select Alert to Acknowledge",
                    alert_options
                )

                if st.button(
                    "Acknowledge Selected Alert"
                ):

                    try:
                        function_post(
                            "hr-acknowledge",
                            {
                                "alert_id": int(
                                    selected_alert_id
                                )
                            }
                        )

                        st.success(
                            "Alert acknowledged."
                        )

                        st.rerun()

                    except Exception as error:
                        st.error(
                            f"Unable to acknowledge alert: {error}"
                        )

    else:
        st.info(
            "No monitoring alerts are available."
        )

    st.divider()

    st.subheader("Application Category Usage")

    if not usage_df.empty:

        st.dataframe(
            usage_df,
            use_container_width=True,
            hide_index=True
        )

        category_column = next(
            (
                column
                for column in [
                    "category",
                    "application_category",
                    "app_category"
                ]
                if column in usage_df.columns
            ),
            None
        )

        duration_column = next(
            (
                column
                for column in [
                    "duration_minutes",
                    "duration",
                    "minutes"
                ]
                if column in usage_df.columns
            ),
            None
        )

        if category_column and duration_column:

            usage_chart = usage_df.copy()

            usage_chart[duration_column] = pd.to_numeric(
                usage_chart[duration_column],
                errors="coerce"
            )

            usage_chart = usage_chart.dropna(
                subset=[duration_column]
            )

            if not usage_chart.empty:

                fig = px.bar(
                    usage_chart,
                    x=category_column,
                    y=duration_column,
                    title="Application Category Usage",
                    labels={
                        category_column: "Category",
                        duration_column: "Duration"
                    }
                )

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

    else:
        st.info(
            "No application category usage data is available."
        )

    st.divider()

    st.subheader("Task Session History")

    if not tasks_df.empty:

        st.dataframe(
            tasks_df,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info(
            "No task session information is available."
        )

    st.divider()

    st.caption(
        "Privacy: WorkPulse AI does not display screenshots, "
        "keystrokes, browser URLs, window titles or page contents "
        "in this monitoring dashboard. Monitoring must remain "
        "transparent and proportionate."
    )


# ============================================================
# 20. HR CAMERA SETUP
# ============================================================

elif selected_page == "Camera Setup":

    st.title("Employee Camera Setup")

    st.caption(
        f"Organization: {company_name}"
    )

    st.warning(
        "Camera access must always be initiated by the employee "
        "with explicit consent. HR cannot secretly activate an "
        "employee's webcam. The employee must click Start Camera."
    )

    if employees.empty:

        st.info(
            "Add employees to your organization before configuring "
            "camera sessions."
        )
        st.stop()

    if "employee_id" not in employees.columns:

        st.error(
            "Employee ID information is unavailable."
        )
        st.stop()

    camera_employee_options = (
        employees[
            [
                "employee_id",
                "employee_name"
            ]
        ]
        .drop_duplicates(
            subset=["employee_id"]
        )
    )

    camera_employee_options["display_name"] = (
        camera_employee_options["employee_name"]
        .fillna("Unknown")
        .astype(str)
        + " ("
        + camera_employee_options["employee_id"].astype(str)
        + ")"
    )

    st.divider()

    st.subheader("1. Configure Employee Camera PIN")

    selected_camera_employee = st.selectbox(
        "Select Employee",
        camera_employee_options["display_name"].tolist(),
        key="camera_pin_employee"
    )

    selected_camera_row = camera_employee_options[
        camera_employee_options["display_name"]
        == selected_camera_employee
    ].iloc[0]

    selected_employee_id = str(
        selected_camera_row["employee_id"]
    )

    with st.form("camera_pin_form"):

        camera_pin = st.text_input(
            "Create 8-digit Camera PIN",
            type="password",
            max_chars=8,
            help="Create an 8-digit PIN for the selected employee."
        )

        confirm_camera_pin = st.text_input(
            "Confirm Camera PIN",
            type="password",
            max_chars=8
        )

        pin_submitted = st.form_submit_button(
            "Save Camera PIN",
            use_container_width=True
        )

    if pin_submitted:

        if (
            len(camera_pin) != 8
            or not camera_pin.isdigit()
        ):

            st.error(
                "Camera PIN must contain exactly 8 digits."
            )

        elif camera_pin != confirm_camera_pin:

            st.error(
                "Camera PIN and confirmation do not match."
            )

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
                    "Camera PIN saved successfully."
                )

            except Exception as error:

                st.error(
                    f"Unable to save camera PIN: {error}"
                )

    st.divider()

    st.subheader("2. View Employee Camera Sessions")

    if st.button(
        "Refresh Camera Sessions",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Loading consented camera sessions..."
            ):

                camera_sessions = function_get(
                    "hr-camera-sessions"
                )

                st.session_state[
                    "workpulse_camera_sessions"
                ] = camera_sessions.get(
                    "sessions",
                    camera_sessions.get(
                        "employees",
                        []
                    )
                )

            st.success(
                "Camera sessions refreshed."
            )

        except Exception as error:

            st.error(
                f"Unable to load camera sessions: {error}"
            )

    camera_sessions = st.session_state.get(
        "workpulse_camera_sessions",
        []
    )

    camera_sessions_df = pd.DataFrame(
        camera_sessions
    )

    if not camera_sessions_df.empty:

        st.dataframe(
            camera_sessions_df,
            use_container_width=True,
            hide_index=True
        )

        active_sessions = camera_sessions_df.copy()

        if "status" in active_sessions.columns:

            active_sessions = active_sessions[
                active_sessions["status"]
                .astype(str)
                .str.lower()
                .isin(
                    [
                        "active",
                        "connected",
                        "consented"
                    ]
                )
            ]

        if "consent_given" in active_sessions.columns:

            active_sessions = active_sessions[
                active_sessions["consent_given"]
                .astype(str)
                .str.lower()
                .isin(
                    [
                        "true",
                        "1",
                        "yes"
                    ]
                )
            ]

        if not active_sessions.empty:

            session_employee_options = (
                active_sessions["employee_id"]
                .astype(str)
                .unique()
                .tolist()
            )

            st.subheader(
                "3. Open Consented Employee Camera"
            )

            camera_employee_id = st.selectbox(
                "Select Active Employee Camera",
                session_employee_options,
                key="active_camera_employee"
            )

            if st.button(
                "Connect to Employee Camera",
                use_container_width=True
            ):

                try:

                    with st.spinner(
                        "Preparing authorized camera connection..."
                    ):

                        camera_response = function_post(
                            "camera-hr-token",
                            {
                                "employee_id": camera_employee_id
                            }
                        )

                    required_fields = [
                        "server_url",
                        "room_name",
                        "identity",
                        "token"
                    ]

                    missing_fields = [
                        field
                        for field in required_fields
                        if not camera_response.get(field)
                    ]

                    if missing_fields:

                        st.error(
                            "Camera connection response is incomplete: "
                            + ", ".join(missing_fields)
                        )

                    else:

                        st.session_state[
                            "hr_camera_data"
                        ] = camera_response

                        st.success(
                            "Authorized camera connection prepared."
                        )

                except Exception as error:

                    st.error(
                        f"Unable to connect to employee camera: {error}"
                    )

        else:

            st.info(
                "No active employee camera sessions with recorded "
                "consent are currently available."
            )

    else:

        st.info(
            "No camera sessions are currently available. "
            "Employees must sign in and explicitly start their cameras."
        )

    if st.session_state.get("hr_camera_data"):

        st.divider()

        st.subheader("Live Camera Viewer")

        render_livekit_viewer(
            st.session_state["hr_camera_data"]
        )

        if st.button(
            "Close Camera Viewer",
            use_container_width=True
        ):

            st.session_state.pop(
                "hr_camera_data",
                None
            )

            st.rerun()


# ============================================================
# 21. EMPLOYEE PORTAL
# ============================================================

elif selected_page == "My Employee Portal":

    st.title("My Employee Portal")

    st.caption(
        f"Welcome, {user_email}"
    )

    if employees.empty:

        st.info(
            "Your employee evaluation information is not available yet. "
            "Please contact your HR administrator."
        )

    else:

        employee_record = employees.iloc[0]

        st.subheader("My Profile")

        profile_col1, profile_col2 = st.columns(2)

        with profile_col1:

            st.write(
                f"**Employee ID:** {employee_record.get('employee_id', 'N/A')}"
            )

            st.write(
                f"**Name:** {employee_record.get('employee_name', 'N/A')}"
            )

            st.write(
                f"**Department:** {employee_record.get('department', 'N/A')}"
            )

        with profile_col2:

            st.write(
                f"**Job Role:** {employee_record.get('job_role', 'N/A')}"
            )

            st.write(
                f"**Experience:** {employee_record.get('experience', 'N/A')} years"
            )

        st.divider()

        st.subheader("My Performance Summary")

        portal_col1, portal_col2, portal_col3 = st.columns(3)

        portal_col1.metric(
            "Performance",
            f"{float(employee_record.get('performance_score', 0)):.2f}"
        )

        portal_col2.metric(
            "Productivity",
            f"{float(employee_record.get('productivity_score', 0)):.2f}%"
        )

        portal_col3.metric(
            "Workload",
            str(
                employee_record.get(
                    "workload_category",
                    "Unknown"
                )
            )
        )

        st.divider()

        st.subheader("My Work Summary")

        work_summary = {
            "Tasks Assigned": employee_record.get(
                "tasks_assigned",
                0
            ),
            "Tasks Completed": employee_record.get(
                "tasks_completed",
                0
            ),
            "Completion Rate": employee_record.get(
                "completion_rate",
                0
            ),
            "Attendance": employee_record.get(
                "attendance",
                0
            ),
            "Working Hours": employee_record.get(
                "working_hours",
                0
            )
        }

        st.dataframe(
            pd.DataFrame(
                list(work_summary.items()),
                columns=[
                    "Metric",
                    "Value"
                ]
            ),
            use_container_width=True,
            hide_index=True
        )

    st.divider()

    # --------------------------------------------------------
    # EMPLOYEE CAMERA AND LIVE MONITORING
    # --------------------------------------------------------

    st.subheader("My Camera & Live Monitoring")

    st.info(
        "Your camera is optional. It remains off until you "
        "explicitly give consent and click Start Camera. "
        "You can stop the camera at any time."
    )

    camera_consent = st.checkbox(
        "I understand and consent to starting my camera "
        "for the authorized live monitoring session.",
        key="employee_camera_consent"
    )

    if camera_consent:

        if st.button(
            "Prepare My Camera Session",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Preparing your secure camera session..."
                ):

                    camera_response = function_post(
                        "camera-employee-token",
                        {
                            "consent_given": True
                        }
                    )

                required_fields = [
                    "server_url",
                    "room_name",
                    "identity",
                    "token"
                ]

                missing_fields = [
                    field
                    for field in required_fields
                    if not camera_response.get(field)
                ]

                if missing_fields:

                    st.error(
                        "Camera session information is incomplete: "
                        + ", ".join(missing_fields)
                    )

                else:

                    st.session_state[
                        "employee_camera_data"
                    ] = camera_response

                    st.success(
                        "Camera session prepared. "
                        "Your camera is still off."
                    )

            except Exception as error:

                st.error(
                    f"Unable to prepare camera session: {error}"
                )

        if st.session_state.get("employee_camera_data"):

            st.warning(
                "Your webcam will start only when you click "
                "Start Camera below."
            )

            render_livekit_publisher(
                st.session_state["employee_camera_data"]
            )

            if st.button(
                "Stop Camera Session",
                use_container_width=True
            ):

                try:

                    function_post(
                        "camera-employee-stop",
                        {}
                    )

                    st.session_state.pop(
                        "employee_camera_data",
                        None
                    )

                    st.success(
                        "Your camera session has been stopped."
                    )

                    st.rerun()

                except Exception as error:

                    st.error(
                        f"Unable to stop camera session: {error}"
                    )

    else:

        st.caption(
            "Camera access has not been enabled. "
            "Your camera remains off."
        )


# ============================================================
# FINAL FOOTER
# ============================================================

st.divider()

st.caption(
    "WorkPulse AI | AI-Based Employee Productivity and "
    "Workload Monitoring System"
)

st.caption(
    "AI predictions are advisory only. Employment decisions "
    "require human review."
)

st.caption(
    "Employee monitoring must remain transparent, "
    "proportionate and consent-based."
)

# ============================================================
# END OF PART 4
# ============================================================
