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
    background:#0B1220 !important;color:#E5EDF7 !important;
}
[data-testid="stHeader"] {background:rgba(11,18,32,.95)!important;}
[data-testid="stMain"] p,[data-testid="stMain"] span,
[data-testid="stMain"] label,[data-testid="stMain"] li,
[data-testid="stMain"] [data-testid="stMarkdownContainer"],
[data-testid="stMain"] [data-testid="stWidgetLabel"],
[data-testid="stMain"] [data-testid="stWidgetLabel"] p {
    color:#D6E2F0 !important;
}
[data-testid="stMain"] h1,[data-testid="stMain"] h2,
[data-testid="stMain"] h3,[data-testid="stMain"] h4 {
    color:#F1F5F9 !important;
}
[data-testid="stSidebar"] {
    background:#111C30 !important;border-right:1px solid #26364F;
}
[data-testid="stSidebar"] * {color:#E5EDF7 !important;}
.main-title {font-size:30px;font-weight:800;color:#F1F5F9;}
.subtitle {color:#94A9C4 !important;font-size:14px;}
.metric-card,[data-testid="stMetric"] {
    background:#16243A;padding:15px;border:1px solid #2A3B55;
    border-radius:12px;
}
[data-testid="stMetricLabel"] {color:#9DB2CA !important;}
[data-testid="stMetricValue"] {color:#F1F5F9 !important;}
[data-testid="stMain"] input,[data-testid="stMain"] textarea {
    background:#142238 !important;color:#F1F5F9 !important;
    -webkit-text-fill-color:#F1F5F9 !important;
    border:1px solid #344966 !important;border-radius:8px !important;
}
[data-baseweb="select"] > div {
    background:#142238 !important;color:#F1F5F9 !important;
    border-color:#344966 !important;
}
[data-baseweb="select"] *,[role="option"] {color:#F1F5F9 !important;}
[role="listbox"] {background:#142238 !important;}
[data-testid="stDataFrame"] {
    background:#142238 !important;border:1px solid #2A3B55;
    border-radius:10px;
}
div.stButton > button,div.stFormSubmitButton > button {
    background:#087F8C;color:#FFFFFF !important;border:1px solid #159AA5;
    border-radius:9px;font-weight:650;min-height:42px;
}
div.stButton > button:hover,div.stFormSubmitButton > button:hover {
    background:#0B9AA6;border-color:#27B6C0;
}
[data-testid="stDownloadButton"] button {
    background:#16243A;color:#E5EDF7 !important;
    border:1px solid #344966;border-radius:9px;
}
[data-testid="stForm"] {
    background:#111C30;border:1px solid #26364F;
    border-radius:12px;padding:16px;
}
.login-panel {
    background:#111C30;border:1px solid #2A3B55;
    border-radius:16px;padding:25px;
}
hr {border-color:#26364F !important;}
a {color:#39C6D0 !important;}
</style>
""", unsafe_allow_html=True)

px.defaults.template = "plotly_dark"
px.defaults.color_discrete_sequence = [
    "#20B8C4", "#688BE8", "#9B7AE8", "#E5A84B", "#50C89B"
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
WORKPULSE_PUBLISHABLE_KEY = get_secret("WORKPULSE_PUBLISHABLE_KEY")
WORKPULSE_FUNCTION_URL = get_secret("WORKPULSE_FUNCTION_URL").rstrip("/")
WORKPULSE_ACCOUNT_FUNCTION_URL = get_secret(
    "WORKPULSE_ACCOUNT_FUNCTION_URL"
).rstrip("/")

if not WORKPULSE_FUNCTION_URL and WORKPULSE_URL:
    WORKPULSE_FUNCTION_URL = WORKPULSE_URL + "/functions/v1/dynamic-task"


def public_headers():
    return {
        "apikey": WORKPULSE_PUBLISHABLE_KEY,
        "Authorization": f"Bearer {WORKPULSE_PUBLISHABLE_KEY}",
        "Content-Type": "application/json"
    }


def authenticated_headers():
    token = st.session_state.get("access_token")
    if not token:
        raise RuntimeError("Your session is not authenticated.")
    return {
        "apikey": WORKPULSE_PUBLISHABLE_KEY,
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }


def response_error(response, default):
    try:
        data = response.json()
        return (
            data.get("msg") or data.get("message")
            or data.get("error_description") or data.get("error")
            or default
        )
    except Exception:
        return response.text or default


def supabase_login(email, password):
    response = requests.post(
        f"{WORKPULSE_URL}/auth/v1/token",
        params={"grant_type": "password"},
        headers=public_headers(),
        json={"email": email, "password": password},
        timeout=25
    )
    if not response.ok:
        raise ValueError(response_error(response, "Login failed."))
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
        raise ValueError(response_error(response, "Sign-up failed."))
    return response.json()


def supabase_send_password_recovery(email):
    email = email.strip()
    if not email or "@" not in email or " " in email:
        raise ValueError("Please enter a valid registered email address.")
    response = requests.post(
        f"{WORKPULSE_URL}/auth/v1/recover",
        params={"redirect_to": PASSWORD_RESET_URL},
        headers=public_headers(),
        json={"email": email},
        timeout=25
    )
    if not response.ok:
        raise ValueError(
            response_error(response, "Unable to request password recovery.")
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
        raise ValueError("Your login session has expired. Please sign in again.")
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
            "WORKPULSE_ACCOUNT_FUNCTION_URL is missing from Streamlit Secrets."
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
            + str(response_error(response, "Account request failed."))
        )
    result = response.json()
    if not result.get("success"):
        raise RuntimeError(result.get("error", "Account request failed."))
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
            + str(response_error(response, "Supabase query failed."))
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
            + str(response_error(response, "Supabase save failed."))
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
            + str(response_error(response, "Supabase upsert failed."))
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
    "employee_screen_data": None,
    "hr_screen_data": None,
    "screen_share_sessions": [],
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
        "WORKPULSE_URL and WORKPULSE_PUBLISHABLE_KEY in Streamlit Secrets."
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
        raise ValueError("Supabase did not return a complete login session.")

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
        "requested_role", "hr_admin"
    )
    st.session_state.signup_name = metadata.get("full_name", "")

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
        login_tab, signup_tab = st.tabs(["Sign In", "Create Account"])

        with login_tab:
            st.markdown('<div class="login-panel">', unsafe_allow_html=True)
            st.subheader("Welcome Back")
            with st.form("supabase_login_form"):
                login_email = st.text_input(
                    "Email address", placeholder="Enter your email"
                )
                login_password = st.text_input(
                    "Password", type="password",
                    placeholder="Enter your password"
                )
                login_submitted = st.form_submit_button(
                    "Sign In", use_container_width=True
                )
            st.markdown("</div>", unsafe_allow_html=True)

            if login_submitted:
                if not login_email.strip() or not login_password:
                    st.error("Enter your email and password.")
                else:
                    try:
                        auth = supabase_login(
                            login_email.strip(), login_password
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
                        supabase_send_password_recovery(recovery_email)
                        st.success(
                            "If an account exists for this email, a password "
                            "recovery email has been requested. Check inbox "
                            "and spam folders."
                        )
                    except Exception as exc:
                        st.error(str(exc))

        with signup_tab:
            st.markdown('<div class="login-panel">', unsafe_allow_html=True)
            st.subheader("Create your WorkPulse account")
            st.caption(
                "Verify your email before signing in. Choosing a role here "
                "does not grant permissions; WorkPulse assigns access only "
                "after the company or invitation setup is completed."
            )
            with st.form("public_signup_form"):
                signup_name = st.text_input(
                    "Full name", placeholder="Enter your full name"
                )
                signup_email = st.text_input(
                    "Email address", placeholder="Enter your email"
                )
                signup_password = st.text_input(
                    "Create password", type="password"
                )
                signup_password_confirm = st.text_input(
                    "Confirm password", type="password"
                )
                requested_role = st.selectbox(
                    "I am registering as",
                    ["HR / Company Admin", "Employee"]
                )
                signup_submit = st.form_submit_button(
                    "Create Account", use_container_width=True
                )

            if signup_submit:
                if not signup_name.strip():
                    st.error("Enter your full name.")
                elif not signup_email.strip() or "@" not in signup_email:
                    st.error("Enter a valid email address.")
                elif len(signup_password) < 8:
                    st.error("Password must contain at least 8 characters.")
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
                            "verification before first sign-in. Open the "
                            "verification email, confirm your address, then "
                            "return to the Sign In tab."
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
            raise ValueError("Your WorkPulse account role is not authorized.")
        if (
            st.session_state.role == "employee"
            and not st.session_state.employee_id
        ):
            raise ValueError("Your employee account has no Employee ID.")
        if not st.session_state.organization_id:
            raise ValueError("Your account has no company assignment.")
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
    st.write("Your email is verified. Complete the next step to activate access.")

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
            "Company name", placeholder="Enter your organization name"
        )
        st.caption(
            "You will become the first HR administrator of this company. "
            "This creates a separate organization; it does not give access "
            "to other companies."
        )
        if st.button("Create Company & Open HR Dashboard", type="primary"):
            if not company_name.strip():
                st.error("Enter your company name.")
            else:
                try:
                    account_management(
                        "create-company",
                        {"company_name": company_name.strip()}
                    )
                    st.success("Company created and HR access assigned.")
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
            "Ask your company's HR administrator for an active invitation "
            "code. Your verified email is matched to the employee directory "
            "when an existing email entry is available."
        )
        if st.button("Join Company & Open Employee Portal", type="primary"):
            if not invite_code.strip():
                st.error("Enter the invitation code.")
            else:
                try:
                    account_management(
                        "join-company",
                        {"invite_code": invite_code.strip()}
                    )
                    st.success("You have joined your company.")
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
# 8. ORGANIZATION-SCOPED DYNAMIC-TASK REQUESTS
# ============================================================


def authenticated_function_headers():
    return authenticated_headers()


def function_get(action, params=None):
    if not WORKPULSE_FUNCTION_URL:
        raise RuntimeError("WorkPulse monitoring function URL is not configured.")
    response = requests.get(
        WORKPULSE_FUNCTION_URL,
        params={"action": action, **(params or {})},
        headers=authenticated_function_headers(),
        timeout=25
    )
    if not response.ok:
        raise RuntimeError(
            f"{response.status_code}: "
            + str(response_error(response, "Monitoring request failed."))
        )
    return response.json()


def function_post(action, payload):
    if not WORKPULSE_FUNCTION_URL:
        raise RuntimeError("WorkPulse monitoring function URL is not configured.")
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
            + str(response_error(response, "Monitoring request failed."))
        )
    return response.json()


# ============================================================
# 9. LIVEKIT VIDEO COMPONENTS
# ============================================================

def render_livekit_publisher(camera_data):
    config = json.dumps(camera_data)
    html = """
    <!DOCTYPE html><html><head>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <script src="https://cdn.jsdelivr.net/npm/livekit-client/dist/livekit-client.umd.min.js"></script>
    <style>
    body{margin:0;padding:12px;background:#111C30;color:#E5EDF7;font-family:Arial}
    .panel{border:1px solid #344966;border-radius:12px;padding:14px}
    video{width:100%;max-height:360px;background:#050A12;border-radius:10px;object-fit:contain}
    button{background:#087F8C;color:white;border:0;border-radius:8px;padding:12px 18px;margin:8px 5px 8px 0;cursor:pointer;font-weight:bold}
    button.stop{background:#B83245}#status{color:#A9C2DC;margin:10px 0}
    </style></head><body><div class="panel">
    <h3>Employee Camera</h3>
    <p>Your camera remains off until you click Start Camera. You can stop the stream whenever you choose.</p>
    <video id="localVideo" autoplay playsinline muted></video>
    <div id="status">Camera is currently off.</div>
    <button id="startButton">Start Camera</button>
    <button id="stopButton" class="stop" disabled>Stop Camera</button>
    </div><script>
    const config=__CAMERA_CONFIG__;let room=null;let localTrack=null;
    const statusElement=document.getElementById("status");
    const startButton=document.getElementById("startButton");
    const stopButton=document.getElementById("stopButton");
    const videoElement=document.getElementById("localVideo");
    function setStatus(m){statusElement.textContent=m;}
    async function stopCamera(){
      try{
        if(localTrack){localTrack.stop();localTrack=null;}
        if(room){await room.disconnect();room=null;}
        videoElement.srcObject=null;startButton.disabled=false;stopButton.disabled=true;
        setStatus("Camera stopped. Use Stop Camera Session in WorkPulse to close the server session.");
      }catch(e){setStatus("Camera stop error: "+e.message);}
    }
    startButton.addEventListener("click",async()=>{
      startButton.disabled=true;
      try{
        if(!window.LivekitClient)throw new Error("LiveKit SDK could not be loaded.");
        setStatus("Requesting camera permission...");
        const LK=window.LivekitClient;localTrack=await LK.createLocalVideoTrack();
        localTrack.attach(videoElement);setStatus("Connecting to secure video room...");
        room=new LK.Room({adaptiveStream:true,dynacast:true});
        await room.connect(config.server_url,config.token);
        await room.localParticipant.publishTrack(localTrack);
        setStatus("Camera is LIVE. Your authorized HR viewer can now connect.");
        stopButton.disabled=false;
      }catch(e){
        if(localTrack){localTrack.stop();localTrack=null;}
        if(room){await room.disconnect();room=null;}
        videoElement.srcObject=null;startButton.disabled=false;
        setStatus("Unable to start camera: "+(e.message||"Unknown error")+". Check browser camera permission.");
      }
    });
    stopButton.addEventListener("click",stopCamera);
    </script></body></html>
    """.replace("__CAMERA_CONFIG__", config)
    components.html(html, height=520, scrolling=False)

def render_livekit_screen_viewer(screen_data):
    """HR-only viewer for an employee's explicitly shared desktop screen."""

    if not screen_data:
        st.info("No screen-sharing session selected.")
        return

    config = json.dumps({
        "server_url": screen_data.get("server_url"),
        "room_name": screen_data.get("room_name"),
        "identity": screen_data.get("identity"),
        "token": screen_data.get("token"),
    })

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <script src="https://cdn.jsdelivr.net/npm/livekit-client/dist/livekit-client.umd.min.js"></script>
        <style>
            body {{
                margin: 0;
                padding: 12px;
                background: #101827;
                color: #e5e7eb;
                font-family: Arial, sans-serif;
            }}
            #screen {{
                width: 100%;
                min-height: 360px;
                max-height: 650px;
                background: #05080f;
                object-fit: contain;
                border: 1px solid #334155;
                border-radius: 10px;
            }}
            #status {{
                margin-bottom: 10px;
                color: #93c5fd;
                font-size: 14px;
            }}
        </style>
    </head>
    <body>
        <div id="status">Connecting to employee screen...</div>
        <video id="screen" autoplay playsinline controls></video>

        <script>
        (async () => {{
            const config = {config};
            const status = document.getElementById("status");
            const video = document.getElementById("screen");

            let room = null;

            function showScreenTrack(track) {{
                if (!track || track.kind !== "video") return;

                try {{
                    video.srcObject = null;
                    track.attach(video);
                    video.play().catch(() => {{}});
                    status.textContent = "Connected — viewing the employee's shared screen.";
                }} catch (error) {{
                    status.textContent = "Unable to display the shared screen.";
                    console.error(error);
                }}
            }}

            try {{
                const LK = window.LivekitClient;

                if (!LK) {{
                    throw new Error("LiveKit library did not load.");
                }}

                room = new LK.Room();

                room.on(LK.RoomEvent.TrackSubscribed, (track, publication) => {{
                    if (
                        publication.source === LK.Track.Source.ScreenShare ||
                        track.source === LK.Track.Source.ScreenShare
                    ) {{
                        showScreenTrack(track);
                    }}
                }});

                room.on(LK.RoomEvent.TrackUnsubscribed, (track, publication) => {{
                    if (
                        publication.source === LK.Track.Source.ScreenShare ||
                        track.source === LK.Track.Source.ScreenShare
                    ) {{
                        track.detach(video);
                        video.srcObject = null;
                        status.textContent = "Employee stopped screen sharing.";
                    }}
                }});

                room.on(LK.RoomEvent.Disconnected, () => {{
                    video.srcObject = null;
                    status.textContent = "Disconnected from the screen-sharing session.";
                }});

                await room.connect(config.server_url, config.token, {{
                    autoSubscribe: true
                }});

                status.textContent = "Connected. Waiting for the employee to share their screen...";

                room.remoteParticipants.forEach((participant) => {{
                    participant.trackPublications.forEach((publication) => {{
                        if (
                            publication.source === LK.Track.Source.ScreenShare &&
                            publication.track
                        ) {{
                            showScreenTrack(publication.track);
                        }}
                    }});
                }});

            }} catch (error) {{
                console.error(error);
                status.textContent = "Connection failed: " + (error.message || "Unknown error");
            }}
        }})();
        </script>
    </body>
    </html>
    """

    components.html(html, height=560, scrolling=False)


def render_livekit_viewer(camera_data):
    config = json.dumps(camera_data)
    html = """
    <!DOCTYPE html><html><head>
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <script src="https://cdn.jsdelivr.net/npm/livekit-client/dist/livekit-client.umd.min.js"></script>
    <style>
    body{margin:0;padding:12px;background:#111C30;color:#E5EDF7;font-family:Arial}
    .panel{border:1px solid #344966;border-radius:12px;padding:14px}
    video{width:100%;max-height:420px;background:#050A12;border-radius:10px;object-fit:contain}
    #status{color:#A9C2DC;margin:10px 0}
    </style></head><body><div class="panel">
    <h3>Live Employee Video</h3><video id="remoteVideo" autoplay playsinline controls></video>
    <div id="status">Connecting to employee camera...</div></div><script>
    const config=__CAMERA_CONFIG__;const videoElement=document.getElementById("remoteVideo");
    const statusElement=document.getElementById("status");
    async function startViewer(){
      try{
        if(!window.LivekitClient)throw new Error("LiveKit SDK could not be loaded.");
        const LK=window.LivekitClient;const room=new LK.Room({adaptiveStream:true,dynacast:true});
        room.on(LK.RoomEvent.TrackSubscribed,(track)=>{
          if(track.kind===LK.Track.Kind.Video){track.attach(videoElement);statusElement.textContent="Connected: receiving employee video.";}
        });
        room.on(LK.RoomEvent.TrackUnsubscribed,(track)=>{track.detach(videoElement);statusElement.textContent="Employee video track ended.";});
        room.on(LK.RoomEvent.Disconnected,()=>{statusElement.textContent="Disconnected from employee camera.";});
        await room.connect(config.server_url,config.token);
        statusElement.textContent="Connected to employee room. Waiting for video...";
        room.remoteParticipants.forEach((p)=>p.trackPublications.forEach((pub)=>{
          if(pub.track){pub.track.attach(videoElement);statusElement.textContent="Connected: receiving employee video.";}
        }));
      }catch(e){statusElement.textContent="Viewer connection failed: "+e.message;}
    }startViewer();
    </script></body></html>
    """.replace("__CAMERA_CONFIG__", config)
    components.html(html, height=560, scrolling=False)

def render_livekit_screen_publisher(screen_data):
    config = json.dumps(screen_data)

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
        font-family: Arial;
    }
    .panel {
        border: 1px solid #344966;
        border-radius: 12px;
        padding: 16px;
    }
    video {
        width: 100%;
        max-height: 420px;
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
    button.stop {
        background: #B83245;
    }
    button:disabled {
        opacity: .5;
        cursor: not-allowed;
    }
    #status {
        color: #A9C2DC;
        margin: 12px 0;
    }
    </style>
    </head>

    <body>
    <div class="panel">
        <h3>Desktop Screen Sharing</h3>

        <p>
        Sharing is optional. Authorized HR personnel can view
        the desktop, window or browser tab you select.
        You can stop sharing whenever you choose.
        </p>

        <video id="screenPreview" autoplay playsinline muted></video>

        <div id="status">Screen sharing is currently OFF.</div>

        <button id="startButton">Start Screen Sharing</button>
        <button id="stopButton" class="stop" disabled>
            Stop Sharing
        </button>
    </div>

    <script>
    const config = __SCREEN_CONFIG__;

    let room = null;
    let localTracks = [];
    let stopping = false;

    const video = document.getElementById("screenPreview");
    const status = document.getElementById("status");
    const startButton = document.getElementById("startButton");
    const stopButton = document.getElementById("stopButton");

    function setStatus(message) {
        status.textContent = message;
    }

    async function closeServerSession() {
        try {
            await fetch(
                config.function_url + "?action=screen-share-employee-stop",
                {
                    method: "POST",
                    headers: {
                        "apikey": config.publishable_key,
                        "Authorization": "Bearer " + config.access_token,
                        "Content-Type": "application/json"
                    },
                    body: JSON.stringify({})
                }
            );
        } catch (error) {
            setStatus("Sharing stopped locally. Server session closure could not be confirmed.");
        }
    }

    async function stopSharing() {
        if (stopping) return;
        stopping = true;

        startButton.disabled = true;
        stopButton.disabled = true;

        try {
            for (const track of localTracks) {
                try {
                    track.stop();
                } catch (e) {}
            }

            localTracks = [];

            if (room) {
                await room.disconnect();
                room = null;
            }

            video.srcObject = null;

            await closeServerSession();

            setStatus("Screen sharing stopped.");
        } finally {
            startButton.disabled = false;
            stopButton.disabled = true;
            stopping = false;
        }
    }

    startButton.addEventListener("click", async () => {
        startButton.disabled = true;

        try {
            if (!window.LivekitClient) {
                throw new Error("LiveKit SDK could not be loaded.");
            }

            const LK = window.LivekitClient;

            setStatus("Choose the desktop, window or browser tab to share.");

            // This native browser picker is opened only after the employee clicks.
            localTracks = await LK.createLocalScreenTracks({
                audio: false
            });

            if (!localTracks.length) {
                throw new Error("No screen track was selected.");
            }

            const videoTrack = localTracks.find(
                track => track.kind === LK.Track.Kind.Video
            );

            if (!videoTrack) {
                throw new Error("No screen video track was created.");
            }

            videoTrack.attach(video);

            videoTrack.mediaStreamTrack.addEventListener(
                "ended",
                () => {
                    stopSharing();
                },
                { once: true }
            );

            setStatus("Connecting to secure screen-sharing room...");

            room = new LK.Room({
                adaptiveStream: true,
                dynacast: true
            });

            await room.connect(config.server_url, config.token);

            for (const track of localTracks) {
                await room.localParticipant.publishTrack(track);
            }

            setStatus("Your selected screen is being shared with authorized HR.");
            stopButton.disabled = false;

        } catch (error) {
            for (const track of localTracks) {
                try {
                    track.stop();
                } catch (e) {}
            }

            localTracks = [];

            if (room) {
                try {
                    await room.disconnect();
                } catch (e) {}
                room = null;
            }

            video.srcObject = null;

            // Close the backend session if the picker was cancelled,
            // permission was denied, or publishing failed.
            await closeServerSession();

            setStatus(
                "Screen sharing could not start: " +
                (error.message || "Unknown error")
            );

            startButton.disabled = false;
            stopButton.disabled = true;
        }
    });

    stopButton.addEventListener("click", stopSharing);
    </script>
    </body>
    </html>
    """.replace("__SCREEN_CONFIG__", config)

    components.html(html, height=560, scrolling=False)


# ============================================================
# 10. LOAD AI MODELS
# ============================================================

@st.cache_resource
def load_models():
    artifact_file = find_project_file(
        "trained_model_artifacts.pkl", MODEL_PATH
    )
    if not artifact_file.exists():
        raise FileNotFoundError(
            "Trained AI model file not found. Expected "
            "models/trained_model_artifacts.pkl or repository root."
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
# 11. TENANT-SCOPED EMPLOYEE DATA
# ============================================================

def normalize_evaluation_rows(directory_rows, evaluation_rows):
    directory = pd.DataFrame(directory_rows)
    evaluations = pd.DataFrame(evaluation_rows)

    if directory.empty:
        directory = pd.DataFrame(
            columns=["employee_id", "full_name", "email", "status"]
        )
    if evaluations.empty:
        evaluations = pd.DataFrame(
            columns=["employee_id", "employee_name", "evaluation_data"]
        )

    if "employee_id" in directory.columns:
        directory["employee_id"] = directory["employee_id"].astype(str)
    if "employee_id" in evaluations.columns:
        evaluations["employee_id"] = evaluations["employee_id"].astype(str)

    merged = directory.merge(
        evaluations,
        on="employee_id",
        how="left",
        suffixes=("_directory", "_evaluation")
    )

    records = []
    for _, row in merged.iterrows():
        raw = row.get("evaluation_data")
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except Exception:
                raw = {}
        if not isinstance(raw, dict):
            raw = {}

        record = dict(raw)
        emp_id = str(row.get("employee_id", ""))
        full_name = (
            row.get("full_name")
            or row.get("employee_name")
            or record.get("Employee_Name")
            or record.get("employee_name")
            or ""
        )
        record["Employee_ID"] = emp_id
        record["Employee_Name"] = str(full_name)
        record["Email"] = row.get("email") or ""
        record["Employee_Status"] = row.get("status") or "active"
        records.append(record)

    return pd.DataFrame(records)


@st.cache_data(ttl=20, show_spinner=False)
def _load_org_employee_data(org_id, user_id, employee_id, access_token):
    headers = {
        "apikey": WORKPULSE_PUBLISHABLE_KEY,
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json"
    }

    if employee_id:
        directory_params = {
            "select": "employee_id,full_name,email,status",
            "organization_id": f"eq.{org_id}",
            "employee_id": f"eq.{employee_id}"
        }
        evaluation_params = {
            "select": "employee_id,employee_name,evaluation_data",
            "organization_id": f"eq.{org_id}",
            "employee_id": f"eq.{employee_id}"
        }
    else:
        directory_params = {
            "select": "employee_id,full_name,email,status",
            "organization_id": f"eq.{org_id}",
            "order": "employee_id.asc"
        }
        evaluation_params = {
            "select": "employee_id,employee_name,evaluation_data",
            "organization_id": f"eq.{org_id}",
            "order": "employee_id.asc"
        }

    d_response = requests.get(
        f"{WORKPULSE_URL}/rest/v1/organization_employees",
        params=directory_params, headers=headers, timeout=30
    )
    if not d_response.ok:
        raise RuntimeError(
            "Could not load company employee directory: "
            + response_error(d_response, "Directory query failed.")
        )

    e_response = requests.get(
        f"{WORKPULSE_URL}/rest/v1/employee_evaluations",
        params=evaluation_params, headers=headers, timeout=30
    )
    if not e_response.ok:
        raise RuntimeError(
            "Could not load company evaluations: "
            + response_error(e_response, "Evaluation query failed.")
        )

    return normalize_evaluation_rows(
        d_response.json(), e_response.json()
    )


def get_employees(force=False):
    if force:
        _load_org_employee_data.clear()
    return _load_org_employee_data(
        str(st.session_state.organization_id),
        str(st.session_state.user_id),
        str(st.session_state.employee_id or ""),
        str(st.session_state.access_token)
    )


def save_employee(record, employee_email):
    org_id = str(st.session_state.organization_id)
    employee_id = str(record["Employee_ID"])

    # Directory record is scoped to this authenticated HR's organization.
    directory_record = {
        "organization_id": org_id,
        "employee_id": employee_id,
        "full_name": str(record["Employee_Name"]),
        "email": employee_email.strip().lower() if employee_email else None,
        "status": "active"
    }
    supabase_rest_upsert(
        "organization_employees",
        directory_record,
        "organization_id,employee_id"
    )

    evaluation_record = {
        "organization_id": org_id,
        "employee_id": employee_id,
        "employee_name": str(record["Employee_Name"]),
        "evaluation_data": record,
        "created_by": str(st.session_state.user_id)
    }
    supabase_rest_upsert(
        "employee_evaluations",
        evaluation_record,
        "organization_id,employee_id"
    )
    get_employees(force=True)


try:
    employees = get_employees()
except Exception as exc:
    st.error(f"Employee data access error: {exc}")
    st.info(
        "The signed-in account can only read employee records permitted "
        "by its organization membership and Supabase row-level security."
    )
    st.stop()


# ============================================================
# 12. AI PREDICTION FUNCTION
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
        "Pending_Task_Rate": (tasks_pending / tasks_assigned) * 100,
        "Working_Hours_Deviation": abs(working_hours - 8),
        "Overtime_Ratio": overtime / max(working_hours, 1),
        "Experience_Level": level
    }

    input_df = pd.DataFrame([input_data], columns=feature_columns)
    performance_input = performance_preprocessor.transform(input_df)
    performance_prediction = performance_model.predict(performance_input)[0]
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
# 13. SIDEBAR NAVIGATION AND LOGOUT
# ============================================================

st.sidebar.markdown("""
<div style="padding:8px 0 15px 0;">
<div style="font-size:30px;">◈</div>
<div style="font-size:23px;font-weight:800;">WorkPulse AI</div>
<div style="font-size:11px;color:#8EA7C5;">EMPLOYEE INTELLIGENCE PLATFORM</div>
</div>
""", unsafe_allow_html=True)
st.sidebar.divider()

if st.session_state.role == "hr_admin":
    pages = [
        "HR Dashboard", "Add Employee", "Employee Directory",
        "AI Analysis", "Evaluation Reports", "Live Monitoring",
        "Camera Setup"
    ]
else:
    pages = ["My Employee Portal"]

selected_page = st.sidebar.radio("NAVIGATION", pages)
st.sidebar.divider()
st.sidebar.caption("SIGNED IN ACCOUNT")
st.sidebar.write(st.session_state.user_email)
st.sidebar.caption("Company: " + str(st.session_state.company_name or ""))
st.sidebar.caption(
    "Role: " + st.session_state.role.replace("_", " ").title()
)
if st.session_state.employee_id:
    st.sidebar.caption("Employee ID: " + str(st.session_state.employee_id))


if st.sidebar.button("Logout", use_container_width=True):
    token = st.session_state.access_token

    if st.session_state.role == "employee":

        # Stop desktop screen sharing first
        try:
            if st.session_state.get("employee_screen_data"):
                function_post("screen-share-employee-stop", {})
        except Exception as exc:
            st.warning(f"Screen-sharing cleanup warning: {exc}")

        # Stop existing camera session
        try:
            function_post("camera-employee-stop", {})
        except Exception:
            pass

    # Supabase logout
    supabase_logout(token)

    # Clear application login session
    clear_login_session()

    st.rerun()



# ============================================================
# 14. HR DASHBOARD
# ============================================================

if selected_page == "HR Dashboard":
    st.markdown("<div class='main-title'>HR Analytics Dashboard</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='subtitle'>Monitor your company's employee productivity, "
        "workload and performance.</div>", unsafe_allow_html=True
    )
    if employees.empty:
        st.warning("No employee records available. Add employees to begin.")
        st.stop()

    total = len(employees)
    avg_productivity = pd.to_numeric(
        employees.get("Productivity_Score", pd.Series(dtype=float)),
        errors="coerce"
    ).mean()
    avg_workload = pd.to_numeric(
        employees.get("Workload_Score", pd.Series(dtype=float)),
        errors="coerce"
    ).mean()
    overloaded = (
        employees.get("Workload_Category", pd.Series(dtype=str))
        .astype(str).eq("Overloaded").sum()
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Employees", f"{total:,}")
    c2.metric("Avg Productivity", f"{avg_productivity:.1f}/100" if pd.notna(avg_productivity) else "—")
    c3.metric("Avg Workload", f"{avg_workload:.1f}/100" if pd.notna(avg_workload) else "—")
    c4.metric("Overloaded Employees", int(overloaded))
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Performance Distribution")
        if "Performance_Category" in employees:
            fig = px.pie(employees, names="Performance_Category", hole=0.55, title="Employee Performance")
            st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("Workload Distribution")
        if "Workload_Category" in employees:
            counts = employees["Workload_Category"].value_counts().rename_axis("Workload_Category").reset_index(name="Employee_Count")
            fig = px.bar(counts, x="Workload_Category", y="Employee_Count", color="Workload_Category", title="Workload Categories")
            st.plotly_chart(fig, use_container_width=True)
    if {"Department", "Productivity_Score"}.issubset(employees.columns):
        st.subheader("Department Productivity")
        dept = employees.groupby("Department", as_index=False)["Productivity_Score"].mean()
        fig = px.bar(dept, x="Department", y="Productivity_Score", color="Productivity_Score", title="Average Productivity by Department")
        st.plotly_chart(fig, use_container_width=True)
    st.subheader("Recent Employee Records")
    st.dataframe(employees.tail(10), use_container_width=True, hide_index=True)


# ============================================================
# 15. ADD EMPLOYEE
# ============================================================

elif selected_page == "Add Employee":
    st.markdown("<div class='main-title'>Employee Registration</div>", unsafe_allow_html=True)
    departments = ["IT", "HR", "Sales", "Finance", "Marketing"]
    role_options = {
        "IT": ["Python Developer", "Web Developer", "Software Tester", "Data Analyst"],
        "HR": ["HR Executive", "Recruiter", "HR Analyst"],
        "Sales": ["Sales Executive", "Business Analyst", "Sales Associate"],
        "Finance": ["Accountant", "Financial Analyst", "Finance Executive"],
        "Marketing": ["Digital Marketer", "SEO Analyst", "Marketing Executive"]
    }
    with st.form("employee_registration"):
        st.subheader("Personal Information")
        col1, col2 = st.columns(2)
        with col1:
            employee_id = st.text_input("Employee ID")
            employee_name = st.text_input("Employee Name")
            employee_email = st.text_input(
                "Employee Email",
                help="Use the employee's sign-up email. HR invitation will match this email to preserve the Employee ID."
            )
            department = st.selectbox("Department", departments)
            job_role = st.selectbox("Job Role", role_options[department])
        with col2:
            experience_type = st.selectbox("Experience Type", ["Fresher", "Experienced"])
            if experience_type == "Fresher":
                experience_years = st.number_input("Experience Years", 0.0, 0.9, 0.0, 0.1)
            else:
                experience_years = st.number_input("Experience Years", 1.0, 40.0, 2.0, 0.5)
            evaluation_days = st.selectbox("Evaluation Period", [30, 60, 90])
        st.divider()
        st.subheader("Employee Work Information")
        col1, col2, col3 = st.columns(3)
        with col1:
            tasks_assigned = st.number_input("Tasks Assigned", 1, 200, 30)
            tasks_completed = st.number_input("Tasks Completed", 0, 200, 25)
        with col2:
            attendance = st.slider("Attendance %", 0.0, 100.0, 95.0)
            working_hours = st.number_input("Daily Working Hours", 0.0, 24.0, 8.0)
        with col3:
            task_accuracy = st.slider("Task Accuracy %", 0.0, 100.0, 90.0)
            deadline_success = st.slider("Deadline Success %", 0.0, 100.0, 85.0)
        overtime_hours = st.number_input("Daily Overtime Hours", 0.0, 12.0, 1.0)
        task_complexity = st.slider("Average Task Complexity", 1.0, 10.0, 5.0)
        submit = st.form_submit_button("Register & Run AI Analysis", use_container_width=True)

    if submit:
        if not employee_id.strip() or not employee_name.strip():
            st.error("Employee ID and Name are required.")
        elif tasks_completed > tasks_assigned:
            st.error("Completed tasks cannot exceed assigned tasks.")
        elif employee_email.strip() and ("@" not in employee_email or " " in employee_email):
            st.error("Enter a valid employee email address.")
        elif not employees.empty and employee_id.strip() in employees["Employee_ID"].astype(str).values:
            st.error("This Employee ID already exists in your company.")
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
                save_employee(result, employee_email)
                st.session_state.last_result = result
                employees = get_employees(force=True)
                st.success("Employee registered in your company and AI analysis completed.")
            except Exception as exc:
                st.error(f"Employee save / AI analysis error: {exc}")

    if st.session_state.last_result:
        result = st.session_state.last_result
        st.divider()
        st.subheader("AI Evaluation Result")
        c1, c2, c3 = st.columns(3)
        c1.metric("Productivity Score", f"{result['Productivity_Score']}/100")
        c2.metric("AI Performance", result["Performance_Category"])
        c3.metric("AI Workload", result["Workload_Category"])
        st.info("AI results are decision-support indicators. HR must review employee context before employment decisions.")


# ============================================================
# 16. EMPLOYEE DIRECTORY
# ============================================================

elif selected_page == "Employee Directory":
    st.markdown("<div class='main-title'>Employee Directory</div>", unsafe_allow_html=True)
    if employees.empty:
        st.warning("No employee records available.")
    else:
        search = st.text_input("Search Employee by ID or Name")
        filtered = employees.copy()
        if search:
            mask = filtered["Employee_ID"].astype(str).str.contains(search, case=False, na=False)
            mask |= filtered["Employee_Name"].astype(str).str.contains(search, case=False, na=False)
            filtered = filtered[mask]
        st.write(f"Showing {len(filtered)} employees")
        st.dataframe(filtered, use_container_width=True, hide_index=True)
        if not filtered.empty:
            selected_id = st.selectbox("View Employee Profile", filtered["Employee_ID"].astype(str).tolist())
            profile = filtered[filtered["Employee_ID"].astype(str) == selected_id].iloc[0]
            st.subheader("Employee Profile")
            st.write("Name:", profile.get("Employee_Name", ""))
            st.write("Email:", profile.get("Email", ""))
            st.write("Department:", profile.get("Department", ""))
            st.write("Job Role:", profile.get("Job_Role", ""))
            st.write("Experience:", profile.get("Experience_Type", ""))
            if pd.notna(profile.get("Productivity_Score")):
                st.metric("Productivity", f"{float(profile['Productivity_Score']):.1f}/100")
            st.write("Workload:", profile.get("Workload_Category", "Not evaluated"))

        st.divider()
        st.subheader("Create Employee Invitation")
        st.caption("Generate a 30-day invitation code. Share it securely with the employee.")
        if st.button("Generate Invitation Code"):
            try:
                invite = account_management("create-invite")
                st.session_state["new_invite_code"] = invite.get("invite_code")
                st.success("Invitation created. Copy and share this code with the employee.")
            except Exception as exc:
                st.error(str(exc))
        if st.session_state.get("new_invite_code"):
            st.code(st.session_state["new_invite_code"])
            st.caption("The invitation code is shown here for this session. Share it only with the intended employee.")


# ============================================================
# 17. AI ANALYSIS
# ============================================================

elif selected_page == "AI Analysis":
    st.markdown("<div class='main-title'>AI Employee Analysis</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Explore AI predictions and workload patterns.</div>", unsafe_allow_html=True)
    if employees.empty:
        st.warning("No employee records available.")
    else:
        selected_id = st.selectbox("Select Employee", employees["Employee_ID"].astype(str).tolist())
        selected = employees[employees["Employee_ID"].astype(str) == selected_id].iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Productivity", f"{float(selected.get('Productivity_Score', 0)):.1f}/100")
        c2.metric("Performance", str(selected.get("Performance_Category", "—")))
        c3.metric("Workload", str(selected.get("Workload_Category", "—")))
        st.subheader("Employee Work Profile")
        metric_fields = [
            ("Attendance", "Attendance"),
            ("Task Accuracy", "Task_Accuracy"),
            ("Deadline Success", "Deadline_Success"),
            ("Completion Percentage", "Completion_Percentage")
        ]
        chart_rows = [
            {"Metric": label, "Score": float(selected.get(field, 0) or 0)}
            for label, field in metric_fields
        ]
        fig = px.bar(pd.DataFrame(chart_rows), x="Metric", y="Score", color="Metric", range_y=[0, 100], title="Employee Performance Indicators")
        st.plotly_chart(fig, use_container_width=True)
        st.info("These are model predictions based on available employee data, not a definitive measure of ability.")


# ============================================================
# 18. EVALUATION REPORTS
# ============================================================

elif selected_page == "Evaluation Reports":
    st.markdown("<div class='main-title'>Evaluation Reports</div>", unsafe_allow_html=True)
    if employees.empty:
        st.warning("No employee data available.")
    else:
        evaluation = employees.copy()
        if "Experience_Type" in evaluation.columns:
            freshers = evaluation[evaluation["Experience_Type"] == "Fresher"]
            st.metric("Fresher Employees", len(freshers))
            if not freshers.empty:
                st.subheader("Fresher Evaluation Summary")
                cols = [
                    "Employee_ID", "Employee_Name", "Evaluation_Days",
                    "Productivity_Score", "Performance_Category",
                    "Workload_Category", "Evaluation_Status"
                ]
                cols = [c for c in cols if c in freshers.columns]
                st.dataframe(freshers[cols], use_container_width=True, hide_index=True)
        st.subheader("Employee Report")
        csv_data = evaluation.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Employee Report CSV",
            data=csv_data,
            file_name="employee_evaluation_report.csv",
            mime="text/csv"
        )


# ============================================================
# 19. LIVE EMPLOYEE MONITORING
# ============================================================

elif selected_page == "Live Monitoring":
    st.markdown("<div class='main-title'>Live Employee Monitoring</div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='subtitle'>Transparent status, task sessions and broad "
        "application-category summaries reported by the employee desktop agent.</div>",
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
        st.info("The HR endpoint requires a valid Supabase hr_admin account.")
        st.stop()

    presence_df = pd.DataFrame(presence_data)
    alerts_df = pd.DataFrame(alert_data)
    usage_df = pd.DataFrame(usage_data)
    tasks_df = pd.DataFrame(task_data)

    if not presence_df.empty and not employees.empty:
        names = employees[["Employee_ID", "Employee_Name"]].copy()
        names["Employee_ID"] = names["Employee_ID"].astype(str)
        presence_df["employee_id"] = presence_df["employee_id"].astype(str)
        presence_df = presence_df.merge(names, left_on="employee_id", right_on="Employee_ID", how="left")
        presence_df["Employee"] = presence_df["Employee_Name"].fillna(presence_df["employee_id"])
    elif not presence_df.empty:
        presence_df["Employee"] = presence_df["employee_id"].astype(str)

    active_count = int((presence_df["status"] == "active").sum()) if not presence_df.empty and "status" in presence_df else 0
    idle_count = int((presence_df["status"] == "idle").sum()) if not presence_df.empty and "status" in presence_df else 0
    break_count = int((presence_df["status"] == "break").sum()) if not presence_df.empty and "status" in presence_df else 0
    unacknowledged = int((~alerts_df["acknowledged"].fillna(False).astype(bool)).sum()) if not alerts_df.empty and "acknowledged" in alerts_df else 0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Active", active_count)
    m2.metric("Idle", idle_count)
    m3.metric("On Break", break_count)
    m4.metric("Unacknowledged Alerts", unacknowledged)
    st.divider()
    st.subheader("Employee Presence")
    if presence_df.empty:
        st.info("No desktop-agent heartbeat has been received yet.")
    else:
        cols = [c for c in ["Employee", "employee_id", "status", "idle_seconds", "current_task", "last_seen", "updated_at"] if c in presence_df]
        st.dataframe(presence_df[cols], use_container_width=True, hide_index=True)
    st.subheader("Manager Alerts")
    if alerts_df.empty:
        st.success("No manager alerts recorded.")
    else:
        pending = alerts_df[~alerts_df["acknowledged"].fillna(False).astype(bool)] if "acknowledged" in alerts_df else alerts_df
        st.dataframe(pending, use_container_width=True, hide_index=True)
        if not pending.empty and "id" in pending:
            alert_id = st.selectbox("Select alert to acknowledge", pending["id"].tolist())
            if st.button("Acknowledge Selected Alert"):
                try:
                    function_post("hr-acknowledge", {"alert_id": int(alert_id)})
                    st.success("Alert acknowledged.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not acknowledge alert: {exc}")
    st.subheader("Application Category Usage")
    st.caption("Broad categories and durations only; no screenshots, keystrokes, browser URLs, window titles or page contents.")
    if usage_df.empty:
        st.info("No application-category usage has been uploaded yet.")
    elif {"app_category", "duration_seconds"}.issubset(usage_df.columns):
        summary = usage_df.groupby("app_category", as_index=False)["duration_seconds"].sum()
        summary["Minutes"] = summary["duration_seconds"] / 60
        fig = px.bar(summary, x="app_category", y="Minutes", title="Reported Time by Application Category")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(summary[["app_category", "Minutes"]], use_container_width=True, hide_index=True)
    st.subheader("Task Session History")
    if tasks_df.empty:
        st.info("No task sessions have been recorded yet.")
    else:
        st.dataframe(tasks_df, use_container_width=True, hide_index=True)
    st.caption("Monitoring data is employee-consented operational context, not a standalone measure of performance.")


# ============================================================
# 20. HR CAMERA SETUP
# ============================================================


elif selected_page == "Camera Setup":
    st.markdown("<div class='main-title'>Employee Camera Setup</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>Configure employee camera credentials and view active consent-based sessions.</div>", unsafe_allow_html=True)

    st.warning(
        "Camera and desktop access must always be initiated by the employee "
        "with explicit consent. HR cannot secretly activate a webcam or desktop."
    )

    # ------------------------------------------------------------
    # EXISTING CAMERA PIN CONFIGURATION
    # ------------------------------------------------------------

    if employees.empty:
        st.warning("No employee records found.")
    else:
        st.subheader("Configure Employee Camera PIN")

        options = employees[["Employee_ID", "Employee_Name"]].copy()
        options["Employee_ID"] = options["Employee_ID"].astype(str)
        options["Display"] = (
            options["Employee_ID"] + " - " +
            options["Employee_Name"].astype(str)
        )

        selected_employee = st.selectbox(
            "Select Employee",
            options["Display"].tolist(),
            key="camera_employee_selection"
        )

        selected_record = options[
            options["Display"] == selected_employee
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
                st.error("PIN must contain exactly 8 digits.")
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
                    st.success("Camera PIN configured successfully.")
                    st.caption(
                        "The PIN is stored as a salted PBKDF2 hash in Supabase."
                    )
                except Exception as exc:
                    st.error(f"PIN configuration failed: {exc}")

    # ------------------------------------------------------------
    # EXISTING CAMERA SESSION OVERVIEW
    # ------------------------------------------------------------

    st.divider()
    st.subheader("Camera Session Overview")

    if st.button("Refresh Camera Sessions"):
        try:
            st.session_state.camera_sessions = (
                function_get("hr-camera-sessions").get("sessions", [])
            )
        except Exception as exc:
            st.error(f"Could not retrieve camera sessions: {exc}")

    sessions = st.session_state.camera_sessions

    if sessions:
        sessions_df = pd.DataFrame(sessions)

        active = (
            sessions_df[
                sessions_df["status"].astype(str).str.lower() == "active"
            ].copy()
            if "status" in sessions_df
            else pd.DataFrame()
        )

        if not active.empty and "consent_given" in active:
            active = active[
                active["consent_given"].fillna(False).astype(bool)
            ]

        if not active.empty and "employee_id" in active:
            st.dataframe(
                sessions_df,
                use_container_width=True,
                hide_index=True
            )

            camera_employee_id = st.selectbox(
                "Choose active employee camera",
                active["employee_id"].astype(str).unique().tolist(),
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

                    if not all(camera_data.get(k) for k in required):
                        raise RuntimeError(
                            "The camera token response is incomplete."
                        )

                    st.session_state.hr_camera_data = camera_data
                    st.success("HR video access token received.")

                except Exception as exc:
                    st.session_state.hr_camera_data = None
                    st.error(
                        f"Could not connect to employee camera: {exc}"
                    )
        else:
            st.info(
                "There are no active, consented employee camera sessions."
            )
    else:
        st.info(
            "No camera sessions loaded. Click Refresh Camera Sessions."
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

    # ------------------------------------------------------------
    # NEW: DESKTOP SCREEN-SHARING SESSION OVERVIEW
    # ------------------------------------------------------------

    st.divider()
    st.subheader("Desktop Screen Sharing")
    st.caption(
        "View desktop sessions only after employees explicitly consent "
        "and start sharing their selected screen or window."
    )

    if st.button(
        "Refresh Screen Share Sessions",
        key="refresh_screen_share_sessions"
    ):
        try:
            result = function_get("hr-screen-share-sessions")
            st.session_state.screen_share_sessions = (
                result.get("sessions", [])
            )
            st.success("Screen-sharing sessions refreshed.")
        except Exception as exc:
            st.error(
                f"Could not retrieve screen-sharing sessions: {exc}"
            )

    screen_sessions = st.session_state.screen_share_sessions

    if screen_sessions:
        screen_df = pd.DataFrame(screen_sessions)

        st.markdown("**Screen-sharing session history**")
        st.dataframe(
            screen_df,
            use_container_width=True,
            hide_index=True
        )

        if "status" in screen_df.columns:
            active_screen = screen_df[
                screen_df["status"].astype(str).str.lower() == "active"
            ].copy()
        else:
            active_screen = pd.DataFrame()

        if (
            not active_screen.empty
            and "consent_given" in active_screen.columns
        ):
            active_screen = active_screen[
                active_screen["consent_given"].fillna(False).astype(bool)
            ]

        if (
            not active_screen.empty
            and "employee_id" in active_screen.columns
        ):
            st.success(
                f"{active_screen['employee_id'].astype(str).nunique()} "
                "employee screen-sharing session(s) are active."
            )

            screen_employee_id = st.selectbox(
                "Select an employee's shared desktop",
                active_screen["employee_id"].astype(str).unique().tolist(),
                key="hr_screen_employee_selection"
            )

            if st.button(
                "View Employee Shared Desktop",
                key="connect_hr_screen_viewer"
            ):
                try:
                    screen_data = function_post(
                        "screen-share-hr-token",
                        {"employee_id": screen_employee_id}
                    )

                    required = [
                        "server_url",
                        "room_name",
                        "identity",
                        "token"
                    ]

                    if not all(screen_data.get(k) for k in required):
                        raise RuntimeError(
                            "The screen-sharing token response is incomplete."
                        )

                    st.session_state.hr_screen_data = screen_data

                    st.success(
                        "Screen-sharing viewer authorization received."
                    )

                except Exception as exc:
                    st.session_state.hr_screen_data = None
                    st.error(
                        f"Could not connect to employee screen: {exc}"
                    )

        else:
            st.info(
                "There are no active, consented desktop screen-sharing sessions."
            )

    else:
        st.info(
            "No desktop screen-sharing sessions loaded. "
            "Click Refresh Screen Share Sessions."
        )

    # ------------------------------------------------------------
    # NEW: HR DESKTOP SCREEN VIEWER
    # ------------------------------------------------------------

    if st.session_state.hr_screen_data:
        st.divider()
        st.subheader("HR Desktop Screen Viewer")

        render_livekit_screen_viewer(
            st.session_state.hr_screen_data
        )

        if st.button(
            "Close Desktop Screen Viewer",
            key="close_hr_screen_viewer"
        ):
            st.session_state.hr_screen_data = None
            st.rerun()


# ============================================================
# 21. EMPLOYEE PORTAL
# ============================================================


elif selected_page == "My Employee Portal":
    st.markdown("<div class='main-title'>My Employee Portal</div>", unsafe_allow_html=True)

    employee_id = str(st.session_state.employee_id)

    if employees.empty:
        st.warning("Your employee profile is not available yet. Please contact HR.")
    else:
        profile_data = employees[
            employees["Employee_ID"].astype(str) == employee_id
        ]

        if profile_data.empty:
            st.error("Your employee profile could not be found.")
        else:
            profile = profile_data.iloc[0]

            st.subheader(f"Welcome, {profile.get('Employee_Name', 'Employee')}!")

            c1, c2, c3 = st.columns(3)
            c1.metric(
                "My Productivity",
                f"{float(profile.get('Productivity_Score', 0)):.1f}/100"
            )
            c2.metric(
                "Performance",
                str(profile.get("Performance_Category", "—"))
            )
            c3.metric(
                "Workload",
                str(profile.get("Workload_Category", "—"))
            )

            st.divider()
            st.subheader("My Work Summary")

            for label, field in [
                ("Employee ID", "Employee_ID"),
                ("Department", "Department"),
                ("Job Role", "Job_Role"),
                ("Experience", "Experience_Type"),
                ("Tasks Assigned", "Tasks_Assigned"),
                ("Tasks Completed", "Tasks_Completed"),
                ("Tasks Pending", "Tasks_Pending"),
                ("Attendance", "Attendance"),
                ("Evaluation Period", "Evaluation_Days")
            ]:
                value = profile.get(field, "Not available")
                st.write(f"{label}:", value)

            st.info(
                "Your AI report is intended to support development "
                "and workload discussions."
            )

            # ------------------------------------------------
            # EXISTING EMPLOYEE CAMERA FUNCTIONALITY
            # ------------------------------------------------

            st.divider()
            st.subheader("My Camera & Live Monitoring")

            st.info(
                "Your camera is optional. It remains off until you "
                "explicitly consent and click Start Camera."
            )

            consent = st.checkbox(
                "I understand and consent to sharing my live camera video "
                "with authorized HR personnel during this session.",
                key="employee_camera_consent"
            )

            if st.button(
                "Prepare Camera Session",
                use_container_width=True
            ):
                if not consent:
                    st.error(
                        "Please provide consent before preparing a camera session."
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

                        if not all(camera_data.get(k) for k in required):
                            raise RuntimeError(
                                "The camera token response is incomplete."
                            )

                        st.session_state.employee_camera_data = camera_data

                        st.success(
                            "Camera session prepared. Camera remains OFF "
                            "until you click Start Camera."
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
                    "After stopping video in the panel, also close "
                    "the server-side session below."
                )

                if st.button(
                    "Stop Camera Session",
                    type="primary",
                    use_container_width=True
                ):
                    try:
                        function_post("camera-employee-stop", {})
                        st.session_state.employee_camera_data = None
                        st.success("Your camera session has been stopped.")
                        st.rerun()

                    except Exception as exc:
                        st.error(
                            f"Could not stop the server camera session: {exc}"
                        )
            else:
                st.caption("Camera status: Not connected.")

            # ------------------------------------------------
            # NEW: EMPLOYEE DESKTOP SCREEN SHARING
            # ------------------------------------------------

            st.divider()
            st.subheader("My Desktop Screen Sharing")

            st.info(
                "Desktop sharing is optional and separate from your camera. "
                "You choose which screen, window, or browser tab to share. "
                "Authorized HR personnel can view the selected content "
                "while the session is active. You can stop sharing at any time."
            )

            screen_consent = st.checkbox(
                "I understand and explicitly consent to sharing the desktop, "
                "window, or browser tab that I select with authorized HR "
                "personnel during this session.",
                key="employee_screen_consent"
            )

            if st.button(
                "Prepare Screen Sharing",
                use_container_width=True,
                key="prepare_employee_screen_sharing"
            ):
                if not screen_consent:
                    st.error(
                        "Please provide explicit consent before preparing "
                        "a screen-sharing session."
                    )
                else:
                    try:
                        screen_data = function_post(
                            "screen-share-employee-token",
                            {"consent_given": True}
                        )

                        required = [
                            "server_url",
                            "room_name",
                            "identity",
                            "token"
                        ]

                        if not all(screen_data.get(k) for k in required):
                            raise RuntimeError(
                                "The screen-sharing token response is incomplete."
                            )

                        # Configuration required by the browser publisher
                        screen_data["function_url"] = st.secrets.get(
                            "WORKPULSE_FUNCTION_URL", ""
                        )

                        screen_data["publishable_key"] = st.secrets.get(
                            "WORKPULSE_PUBLISHABLE_KEY", ""
                        )

                        screen_data["access_token"] = (
                            st.session_state.get("access_token", "")
                        )

                        if not all([
                            screen_data["function_url"],
                            screen_data["publishable_key"],
                            screen_data["access_token"]
                        ]):
                            raise RuntimeError(
                                "Screen-sharing configuration is incomplete. "
                                "Check the Streamlit secrets and employee "
                                "authentication session."
                            )

                        st.session_state.employee_screen_data = screen_data

                        st.success(
                            "Screen-sharing session prepared. "
                            "Your screen is not shared until you click "
                            "Start Screen Sharing and select a screen."
                        )

                    except Exception as exc:
                        st.session_state.employee_screen_data = None

                        st.error(
                            f"Could not prepare screen sharing: {exc}"
                        )

            # ------------------------------------------------
            # EMPLOYEE SCREEN-SHARING CONTROL PANEL
            # ------------------------------------------------

            if st.session_state.employee_screen_data:
                st.divider()
                st.subheader("Desktop Screen-Sharing Control Panel")

                st.warning(
                    "Only share content you are comfortable showing "
                    "to authorized HR personnel. Close private documents "
                    "and sensitive information before selecting your screen."
                )

                render_livekit_screen_publisher(
                    st.session_state.employee_screen_data
                )

                if st.button(
                    "Stop Desktop Screen Sharing",
                    type="primary",
                    use_container_width=True,
                    key="stop_employee_screen_sharing"
                ):
                    try:
                        function_post(
                            "screen-share-employee-stop",
                            {}
                        )

                        st.session_state.employee_screen_data = None

                        st.success(
                            "Your desktop screen-sharing session has been stopped."
                        )

                        st.rerun()

                    except Exception as exc:
                        st.error(
                            "Could not confirm server-side screen-sharing "
                            f"termination: {exc}"
                        )

            else:
                st.caption(
                    "Desktop screen-sharing status: Not connected."
                )


# ============================================================
# 22. FOOTER
# ============================================================

st.divider()
st.caption("WorkPulse AI | AI-Based Employee Productivity and Workload Monitoring System")
st.caption("AI predictions are advisory only. Employment decisions require human review.")
st.caption("Employee monitoring must remain transparent, proportionate and consent-based.")
