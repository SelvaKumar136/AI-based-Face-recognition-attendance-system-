"""
app.py — FaceAttend Campus Attendance Portal
Clean dual-portal architecture:
  - Student Portal (Default Homepage): Face Check-In kiosk + My Attendance lookup
    (zero admin/training controls exposed)
  - Staff / Teacher Portal (PIN-Protected): Analytics, Reports, Browser Enrollment & Model Training
"""

import html
import os
import shutil
import sqlite3
from datetime import date, datetime

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from config import INSTITUTE_NAME, TEACHER_PIN, DATASET_DIR, EXPORTS_DIR
from database import (
    init_db,
    add_student,
    get_all_students,
    get_student_by_roll,
    get_attendance_for_date,
    get_attendance_for_student,
    get_all_attendance,
    get_daily_attendance_counts,
    mark_attendance,
    already_marked_today,
    update_student,
    delete_student,
)
from face_utils import (
    sface_models_available,
    create_yunet_detector,
    create_sface_recognizer,
    resize_max_dim,
    load_embeddings,
    load_recognizer,
    format_confidence,
    recognize_face_in_frame,
    save_face_sample_from_frame,
)
from train_model import train_model
from download_models import ensure_models
from ui_components import (
    inject_academic_theme,
    render_header,
    render_kpi_grid,
    build_student_row_html,
    render_panel,
    render_panel_header_inline,
)

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=f"FaceAttend — {INSTITUTE_NAME}",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="auto",
)


@st.cache_resource(show_spinner="Initializing face recognition models...")
def _bootstrap_models():
    try:
        if not sface_models_available():
            ensure_models()
        if sface_models_available():
            return (
                create_yunet_detector(score_threshold=0.6),
                create_sface_recognizer(),
            )
    except Exception:
        return None, None
    return None, None


def _get_teacher_pin():
    try:
        return str(st.secrets["FACEATTEND_TEACHER_PIN"])
    except Exception:
        return TEACHER_PIN


init_db()
detector_cached, sface_cached = _bootstrap_models()
inject_academic_theme()


def _active_engine_status():
    labels, _ = load_embeddings()
    if sface_models_available() and labels is not None and len(labels) > 0:
        return "YuNet + SFace Active", f"128-D embeddings ({len(labels)} enrolled)"
    if sface_models_available():
        return "YuNet + SFace Ready", "Enroll first student to train"
    if load_recognizer() is not None:
        return "Haar + LBPH Fallback", "Legacy model loaded"
    return "Model Not Trained", "Enroll students & train model"


def _sample_count(label_id, roll_no):
    student_dir = os.path.join(DATASET_DIR, f"{label_id}_{roll_no}")
    if not os.path.isdir(student_dir):
        return 0
    return sum(1 for f in os.listdir(student_dir) if f.lower().endswith((".jpg", ".png")))


def _next_sample_index(student_dir):
    if not os.path.isdir(student_dir):
        return 0
    existing = []
    for fname in os.listdir(student_dir):
        stem, ext = os.path.splitext(fname)
        if ext.lower() in (".jpg", ".png") and stem.isdigit():
            existing.append(int(stem))
    return max(existing, default=0)


def _decode_uploaded_image(uploaded_file):
    if uploaded_file is None:
        return None
    raw_bytes = np.frombuffer(uploaded_file.getvalue(), dtype=np.uint8)
    img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
    return resize_max_dim(img, max_dim=960)


def _save_export_csv(df, filename):
    path = os.path.join(EXPORTS_DIR, filename)
    df.to_csv(path, index=False)
    return path


# ── Load Shared Data ───────────────────────────────────────────────────────────
today_str = date.today().strftime("%Y-%m-%d")
today_display = date.today().strftime("%a, %b %d, %Y")
now_str = datetime.now().strftime("%I:%M %p")

today_rows = get_attendance_for_date(today_str)
all_rows = get_all_attendance()
students = get_all_students()

total_students = len(students)
present_today = len(today_rows)
absent_today = max(0, total_students - present_today)
att_pct = int((present_today / total_students * 100) if total_students > 0 else 0)
total_records = len(all_rows)
unique_days = len({r[3] for r in all_rows}) if all_rows else 0
present_label_ids = {r[0] for r in today_rows}

if "portal_mode" not in st.session_state:
    st.session_state["portal_mode"] = "student"
if "teacher_authenticated" not in st.session_state:
    st.session_state["teacher_authenticated"] = False

# ── Top Navigation Bar (Works identically on Desktop & Mobile) ─────────────────
nav_col1, nav_col2, nav_col3 = st.columns([4, 1.3, 1.3])
with nav_col1:
    st.markdown(
        f'<div style="font-size:0.85rem;font-weight:700;color:#0f2942;padding-top:6px;">'
        f"🎓 FaceAttend &nbsp;·&nbsp; {html.escape(INSTITUTE_NAME)}</div>",
        unsafe_allow_html=True,
    )
with nav_col2:
    if st.button(
        "🎓 Student Portal",
        type="primary" if st.session_state["portal_mode"] == "student" else "secondary",
        width="stretch",
    ):
        st.session_state["portal_mode"] = "student"
        st.rerun()
with nav_col3:
    if st.button(
        "👩‍🏫 Staff Portal",
        type="primary" if st.session_state["portal_mode"] == "teacher" else "secondary",
        width="stretch",
    ):
        st.session_state["portal_mode"] = "teacher"
        st.rerun()

# ── Sidebar (Role-specific, never leaks Staff/Training info to Students) ───────
with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand">'
        '<div class="sidebar-brand-title">🎓 FaceAttend</div>'
        f'<div class="sidebar-brand-sub">{html.escape(INSTITUTE_NAME)}</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    if st.session_state["portal_mode"] == "student":
        st.markdown('<div class="sidebar-nav-label">Student Kiosk</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sidebar-engine-box">'
            '<div class="sidebar-engine-title">● Check-In Open</div>'
            '<div class="sidebar-engine-sub">Capture your photo to mark attendance or look up your record by Roll Number.</div>'
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown('<div class="sidebar-nav-label">Staff / Teacher Portal</div>', unsafe_allow_html=True)
        if st.session_state["teacher_authenticated"]:
            engine_title, engine_sub = _active_engine_status()
            st.markdown(
                '<div class="sidebar-engine-box">'
                f'<div class="sidebar-engine-title">● {html.escape(engine_title)}</div>'
                f'<div class="sidebar-engine-sub">{html.escape(engine_sub)}</div>'
                "</div>"
                '<div style="margin-top:16px;padding:0 2px;">'
                '<div style="display:flex;justify-content:space-between;font-size:0.76rem;">'
                f'<span>Today\'s Rate</span><strong>{att_pct}% ({present_today}/{total_students})</strong>'
                "</div>"
                f'<div class="progress-track"><div class="progress-fill" style="width:{att_pct}%;"></div></div>'
                "</div>",
                unsafe_allow_html=True,
            )
            st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
            if st.button("Lock Staff Portal", width="stretch"):
                st.session_state["teacher_authenticated"] = False
                st.session_state["portal_mode"] = "student"
                st.rerun()
        else:
            st.markdown(
                '<div class="sidebar-engine-box">'
                '<div class="sidebar-engine-title">🔒 Restricted Area</div>'
                '<div class="sidebar-engine-sub">Enter faculty passcode to access analytics and enrollment.</div>'
                "</div>",
                unsafe_allow_html=True,
            )


# ══════════════════════════════════════════════════════════════════════════════
# PORTAL 1: STUDENT PORTAL (Default Homepage — No Staff/Training Controls)
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state["portal_mode"] == "student":
    render_header(
        "Student Attendance Kiosk",
        f"{INSTITUTE_NAME} · Verify your Face ID to mark attendance or view your record",
        f"{today_display} · {now_str}",
    )

    tab_checkin, tab_lookup = st.tabs(["📸  Face Check-In", "📋  My Attendance"])

    with tab_checkin:
        col_cam, col_res = st.columns([3, 2], gap="large")
        captured_img = None

        with col_cam:
            with st.container(border=True):
                render_panel_header_inline("Camera Verification", "Face ID Check-In")
                cam_photo = st.camera_input(
                    "Position your face clearly in the frame and click Take Photo",
                    key="student_checkin_cam",
                )
                with st.expander("Or upload a face photo"):
                    uploaded_photo = st.file_uploader(
                        "Upload JPG/PNG photo",
                        type=["jpg", "jpeg", "png"],
                        key="student_checkin_upload",
                    )

                if cam_photo is not None:
                    captured_img = _decode_uploaded_image(cam_photo)
                elif uploaded_photo is not None:
                    captured_img = _decode_uploaded_image(uploaded_photo)

        with col_res:
            with st.container(border=True):
                render_panel_header_inline("Check-In Status", today_display)

                if captured_img is None:
                    st.markdown(
                        '<div class="empty-box">'
                        "<strong>Ready for Face Verification</strong>"
                        "Take a photo on the left to automatically log today's attendance."
                        "</div>",
                        unsafe_allow_html=True,
                    )
                    st.info("Tip: Face good lighting directly and remove face coverings.")
                else:
                    result = recognize_face_in_frame(
                        captured_img,
                        detector=detector_cached,
                        sface=sface_cached,
                    )
                    if result["annotated_bgr"] is not None:
                        st.image(
                            cv2.cvtColor(result["annotated_bgr"], cv2.COLOR_BGR2RGB),
                            caption="Verification Result",
                            width="stretch",
                        )

                    status = result["status"]
                    if status == "matched":
                        lid = result["label_id"]
                        name = result["name"]
                        score = result["score"]
                        eng = result["engine"]
                        roll_no = next((r[1] for r in students if r[0] == lid), str(lid))

                        was_new = mark_attendance(lid, score, engine=eng)
                        if was_new:
                            st.success(
                                f"Welcome, **{name}** (Roll: {roll_no})! Attendance marked for {today_str}."
                            )
                        else:
                            st.info(
                                f"Welcome back, **{name}** (Roll: {roll_no}). Already marked present today."
                            )

                        row_html = build_student_row_html(
                            name=name,
                            meta=f"Roll No: {roll_no} · Verified at {datetime.now().strftime('%I:%M %p')}",
                            status_label="Present",
                            status_tone="present",
                            extra_pills=[format_confidence(score, eng)],
                        )
                        st.markdown(row_html, unsafe_allow_html=True)

                    elif status == "unknown":
                        st.error(
                            "Face not recognized. Please retry in better lighting or contact faculty."
                        )
                    elif status == "no_face":
                        st.warning(
                            "No face detected in the photo. Please look directly at the camera and try again."
                        )
                    else:
                        st.info(
                            "Attendance check-in is not active yet. Please contact your faculty/staff."
                        )

    with tab_lookup:
        roll_query = st.text_input(
            "Enter your Roll Number",
            placeholder="e.g. 1 or CS101",
            key="student_lookup_roll",
        ).strip()

        if not roll_query:
            st.info("Enter your Roll Number above to view your attendance rate and check-in history.")
        else:
            student = get_student_by_roll(roll_query)
            if student is None:
                st.warning(f"No enrolled student found with Roll Number `{roll_query}`.")
            else:
                lid, roll_no, name = student
                history = get_attendance_for_student(lid)
                attended_days = len(history)
                personal_pct = int((attended_days / unique_days * 100) if unique_days > 0 else 0)
                is_present_now = already_marked_today(lid)

                render_kpi_grid(
                    [
                        {"label": "Student Name", "value": name, "note": f"Roll No: {roll_no}", "tone": "navy"},
                        {
                            "label": "Today's Status",
                            "value": "Present" if is_present_now else "Pending",
                            "note": today_display,
                            "tone": "green" if is_present_now else "amber",
                        },
                        {
                            "label": "Sessions Attended",
                            "value": attended_days,
                            "note": f"Out of {unique_days} session day(s)",
                            "tone": "navy",
                        },
                        {
                            "label": "Attendance Rate",
                            "value": f"{personal_pct}%",
                            "note": "Overall participation",
                            "tone": "green" if personal_pct >= 75 else "amber",
                        },
                    ],
                    cols=4,
                )

                if history:
                    df_hist = pd.DataFrame(
                        [
                            (dt, tm, format_confidence(conf, eng), eng.upper(), "Present")
                            for dt, tm, conf, eng in history
                        ],
                        columns=["Date", "Time", "Match Score", "Engine", "Status"],
                    )
                    st.dataframe(df_hist, width="stretch", hide_index=True)
                else:
                    st.info("No attendance check-ins recorded for your Roll Number yet.")


# ══════════════════════════════════════════════════════════════════════════════
# PORTAL 2: STAFF / TEACHER PORTAL (PIN-Protected)
# ══════════════════════════════════════════════════════════════════════════════
else:
    if not st.session_state["teacher_authenticated"]:
        render_header(
            "Staff & Faculty Sign-In",
            f"{INSTITUTE_NAME} · Restricted to teachers & administrators",
            "Protected Access",
        )
        with st.container(border=True):
            st.subheader("Enter Staff Passcode")
            pin_input = st.text_input("Passcode", type="password", placeholder="Enter staff PIN")
            c_unlock, c_back, _ = st.columns([1.3, 1.3, 3])
            with c_unlock:
                if st.button("Unlock Staff Portal", type="primary", width="stretch"):
                    if pin_input == _get_teacher_pin():
                        st.session_state["teacher_authenticated"] = True
                        st.rerun()
                    else:
                        st.error("Incorrect passcode. Please try again.")
            with c_back:
                if st.button("Back to Student Portal", width="stretch"):
                    st.session_state["portal_mode"] = "student"
                    st.rerun()
            st.caption("Demo passcode: `1234` (override via `FACEATTEND_TEACHER_PIN`).")
    else:
        engine_title, engine_sub = _active_engine_status()

        active_teacher_page = st.radio(
            "Staff Section",
            ["Overview", "Today's Attendance", "History & Reports", "Enroll & Manage"],
            horizontal=True,
            label_visibility="collapsed",
            key="staff_top_nav",
        )

        header_meta = {
            "Overview": ("Campus Attendance Overview", f"{INSTITUTE_NAME} · Faculty Dashboard"),
            "Today's Attendance": ("Daily Attendance Roll", f"Session Date: {today_display}"),
            "History & Reports": ("Attendance History & Exports", "Search, filter, and download official logs"),
            "Enroll & Manage": ("Enroll Students & Manage Model", "Register faces in browser or manage roster"),
        }
        h_title, h_sub = header_meta[active_teacher_page]
        render_header(h_title, h_sub, f"{today_display} · {now_str}")

        # ── Teacher Page 1: Overview ──────────────────────────────────────────
        if active_teacher_page == "Overview":
            render_kpi_grid(
                [
                    {"label": "Enrolled Students", "value": total_students, "note": "Registered in portal", "tone": "navy"},
                    {"label": "Present Today", "value": present_today, "note": f"{att_pct}% attendance rate", "tone": "green"},
                    {"label": "Absent Today", "value": absent_today, "note": "Not yet checked in", "tone": "red"},
                    {"label": "Total Check-ins", "value": total_records, "note": f"Across {unique_days} session day(s)", "tone": "amber"},
                ],
                cols=4,
            )

            col_p, col_a = st.columns(2, gap="large")
            with col_p:
                present_html = "".join(
                    build_student_row_html(
                        name=name,
                        meta=f"Roll: {roll} · Checked in {tm}",
                        status_label="Present",
                        status_tone="present",
                        extra_pills=[format_confidence(conf, eng)],
                    )
                    for _, roll, name, _, tm, conf, eng in today_rows
                )
                render_panel(
                    title="Present Today",
                    badge_text=f"{present_today} student{'s' if present_today != 1 else ''}",
                    badge_tone="green",
                    body_html=present_html,
                    empty_title="No check-ins recorded today",
                    empty_desc="Students can check in via the Student Portal.",
                )

            with col_a:
                absent_students = [s for s in students if s[0] not in present_label_ids]
                absent_html = "".join(
                    build_student_row_html(
                        name=name,
                        meta=f"Roll: {roll} · Enrolled {reg[:10]}",
                        status_label="Absent",
                        status_tone="absent",
                    )
                    for _, roll, name, reg in absent_students
                )
                render_panel(
                    title="Absent Today",
                    badge_text=f"{absent_today} student{'s' if absent_today != 1 else ''}",
                    badge_tone="red",
                    body_html=absent_html,
                    empty_title="No students enrolled" if total_students == 0 else "100% Attendance",
                    empty_desc=(
                        "Go to Enroll & Manage to register students."
                        if total_students == 0
                        else "All enrolled students are present today."
                    ),
                )

            col_trend, col_pipe = st.columns([3, 2], gap="large")
            with col_trend:
                with st.container(border=True):
                    render_panel_header_inline("Recent Session Attendance Trend", "Last 14 sessions")
                    trend_rows = get_daily_attendance_counts(limit_days=14)
                    if trend_rows:
                        trend_df = pd.DataFrame(trend_rows, columns=["Date", "Present"])
                        max_present = max(int(trend_df["Present"].max()), 1)
                        step = max(1, (max_present + 4) // 5)
                        y_ticks = list(range(0, max_present + step, step))
                        chart = (
                            alt.Chart(trend_df)
                            .mark_bar(color="#1d4ed8", cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=36)
                            .encode(
                                x=alt.X("Date:N", title="Session Date", axis=alt.Axis(labelAngle=0)),
                                y=alt.Y(
                                    "Present:Q",
                                    title="Students Present",
                                    axis=alt.Axis(values=y_ticks, format="d"),
                                    scale=alt.Scale(domain=[0, y_ticks[-1]]),
                                ),
                                tooltip=["Date", "Present"],
                            )
                            .properties(height=220)
                        )
                        st.altair_chart(chart, width="stretch")
                    else:
                        st.markdown(
                            '<div class="empty-box"><strong>No session history yet</strong>'
                            "Trend chart appears after check-ins are logged.</div>",
                            unsafe_allow_html=True,
                        )

            with col_pipe:
                pipeline_html = (
                    '<div class="att-row"><div><div class="att-name">1. Face Detection</div>'
                    '<div class="att-meta">YuNet CNN (5-point landmark alignment)</div></div></div>'
                    '<div class="att-row"><div><div class="att-name">2. Feature Embedding</div>'
                    '<div class="att-meta">SFace 128-D cosine matching (LBPH fallback)</div></div></div>'
                    '<div class="att-row"><div><div class="att-name">3. Dual Access Mode</div>'
                    '<div class="att-meta">Student Kiosk + PIN-protected Staff Portal</div></div></div>'
                )
                render_panel(
                    title="Recognition Pipeline",
                    badge_text=engine_title,
                    body_html=pipeline_html,
                )

        # ── Teacher Page 2: Today's Attendance ────────────────────────────────
        elif active_teacher_page == "Today's Attendance":
            render_kpi_grid(
                [
                    {"label": "Present Today", "value": present_today, "note": "Verified check-ins", "tone": "green"},
                    {"label": "Absent Today", "value": absent_today, "note": "Pending check-in", "tone": "red"},
                    {"label": "Attendance Rate", "value": f"{att_pct}%", "note": f"{present_today} of {total_students} students", "tone": "navy"},
                ],
                cols=3,
            )

            tab_p, tab_a = st.tabs(["Present Students", "Absent Students"])

            with tab_p:
                if today_rows:
                    rows_html = "".join(
                        build_student_row_html(
                            name=name,
                            meta=f"Roll No: {roll}",
                            status_label="Present",
                            status_tone="present",
                            extra_pills=[format_confidence(conf, eng), tm],
                        )
                        for _, roll, name, _, tm, conf, eng in today_rows
                    )
                    render_panel("Verified Check-ins", f"{present_today} present", "green", rows_html)

                    df_today = pd.DataFrame(
                        [
                            (roll, name, dt, tm, format_confidence(conf, eng), eng.upper())
                            for _, roll, name, dt, tm, conf, eng in today_rows
                        ],
                        columns=["Roll No", "Name", "Date", "Time", "Match Score", "Engine"],
                    )
                    csv_bytes = df_today.to_csv(index=False).encode("utf-8")
                    col_b1, col_b2, _ = st.columns([1.2, 1.3, 4])
                    with col_b1:
                        st.download_button(
                            "Download Today's CSV",
                            csv_bytes,
                            file_name=f"attendance_{today_str}.csv",
                            mime="text/csv",
                        )
                    with col_b2:
                        if st.button("Save Snapshot to exports/"):
                            saved = _save_export_csv(df_today, f"attendance_{today_str}.csv")
                            st.success(f"Saved to {os.path.basename(saved)}")
                else:
                    st.info("No students marked present today.")

            with tab_a:
                absent_students = [s for s in students if s[0] not in present_label_ids]
                if absent_students:
                    rows_html = "".join(
                        build_student_row_html(
                            name=name,
                            meta=f"Roll No: {roll} · Registered {reg[:10]}",
                            status_label="Absent",
                            status_tone="absent",
                        )
                        for _, roll, name, reg in absent_students
                    )
                    render_panel("Not Yet Checked In", f"{absent_today} absent", "red", rows_html)
                elif total_students == 0:
                    st.info("No students enrolled yet.")
                else:
                    st.success("All enrolled students are present today.")

        # ── Teacher Page 3: History & Reports ─────────────────────────────────
        elif active_teacher_page == "History & Reports":
            render_kpi_grid(
                [
                    {"label": "Total Records", "value": total_records, "note": "Logged check-ins", "tone": "navy"},
                    {"label": "Session Days", "value": unique_days, "note": "Distinct dates", "tone": "amber"},
                    {"label": "Enrolled Students", "value": total_students, "note": "Active roster", "tone": "green"},
                ],
                cols=3,
            )

            col1, col2, col3 = st.columns([2, 1, 1])
            with col1:
                search = st.text_input("Search by name or roll number", placeholder="e.g. Selva or 1")
            with col2:
                date_from = st.date_input("From date", value=None)
            with col3:
                date_to = st.date_input("To date", value=None)

            if all_rows:
                df_all = pd.DataFrame(
                    [
                        (roll, name, dt, tm, format_confidence(conf, eng), eng.upper(), "Present")
                        for _, roll, name, dt, tm, conf, eng in all_rows
                    ],
                    columns=["Roll No", "Name", "Date", "Time", "Match Score", "Engine", "Status"],
                )
                filtered = df_all.copy()

                if search:
                    filtered = filtered[
                        filtered["Name"].str.contains(search, case=False, na=False)
                        | filtered["Roll No"].str.contains(search, case=False, na=False)
                    ]
                if date_from:
                    filtered = filtered[filtered["Date"] >= str(date_from)]
                if date_to:
                    filtered = filtered[filtered["Date"] <= str(date_to)]

                st.caption(f"Showing {len(filtered)} of {len(df_all)} record(s)")
                st.dataframe(filtered, width="stretch", hide_index=True)

                col_d1, col_d2, _ = st.columns([1.3, 1.3, 4])
                with col_d1:
                    st.download_button(
                        "Download Full History CSV",
                        df_all.to_csv(index=False).encode("utf-8"),
                        file_name="attendance_full_history.csv",
                        mime="text/csv",
                    )
                with col_d2:
                    if len(filtered) < len(df_all):
                        st.download_button(
                            "Download Filtered CSV",
                            filtered.to_csv(index=False).encode("utf-8"),
                            file_name="attendance_filtered.csv",
                            mime="text/csv",
                        )
            else:
                st.info("No attendance records yet.")

        # ── Teacher Page 4: Enroll & Manage ───────────────────────────────────
        elif active_teacher_page == "Enroll & Manage":
            if "enroll_feedback" in st.session_state:
                level, msg = st.session_state.pop("enroll_feedback")
                if level == "success":
                    st.success(msg)
                else:
                    st.warning(msg)

            engine_kpi_val = "SFace" if sface_models_available() else "LBPH"
            render_kpi_grid(
                [
                    {"label": "Enrolled Students", "value": total_students, "note": "Active roster", "tone": "navy"},
                    {"label": "Present Today", "value": present_today, "note": "Checked in today", "tone": "green"},
                    {"label": "Recognition Engine", "value": engine_kpi_val, "note": engine_sub, "tone": "amber"},
                ],
                cols=3,
            )

            with st.container(border=True):
                render_panel_header_inline(
                    "Enroll New Student (Browser)",
                    "SFace needs 1–5 clear photos",
                )
                col_e1, col_e2 = st.columns(2)
                with col_e1:
                    enroll_roll = st.text_input("Roll Number", placeholder="e.g. CS105", key="enroll_roll")
                with col_e2:
                    enroll_name = st.text_input("Full Name (required for new student)", placeholder="e.g. Aarav Kumar", key="enroll_name")

                col_src1, col_src2 = st.columns(2)
                with col_src1:
                    enroll_cam = st.camera_input("Capture Face Snapshot", key="enroll_cam")
                with col_src2:
                    enroll_uploads = st.file_uploader(
                        "Or upload 1–5 face photos (JPG/PNG)",
                        type=["jpg", "jpeg", "png"],
                        accept_multiple_files=True,
                        key="enroll_uploads",
                    )

                if st.button("Save Face Sample(s) & Train Model", type="primary"):
                    roll_clean = enroll_roll.strip()
                    name_clean = enroll_name.strip()
                    frames = []
                    if enroll_cam is not None:
                        img = _decode_uploaded_image(enroll_cam)
                        if img is not None:
                            frames.append(img)
                    for up in enroll_uploads or []:
                        img = _decode_uploaded_image(up)
                        if img is not None:
                            frames.append(img)

                    if not roll_clean:
                        st.error("Roll Number is required.")
                    elif not frames:
                        st.error("Capture a camera snapshot or upload at least one face photo.")
                    else:
                        existing = get_student_by_roll(roll_clean)
                        if existing:
                            lid, roll_clean, final_name = existing
                        elif not name_clean:
                            st.error("Full Name is required when registering a new Roll Number.")
                            lid = None
                        else:
                            lid = add_student(roll_clean, name_clean)
                            final_name = name_clean

                        if lid is not None:
                            student_dir = os.path.join(DATASET_DIR, f"{lid}_{roll_clean}")
                            next_idx = _next_sample_index(student_dir)
                            saved_count = 0
                            for frame in frames:
                                ok, msg = save_face_sample_from_frame(
                                    frame,
                                    student_dir,
                                    next_idx + 1,
                                    detector=detector_cached,
                                    sface=sface_cached,
                                )
                                if ok:
                                    next_idx += 1
                                    saved_count += 1
                                else:
                                    st.warning(msg)

                            if saved_count > 0:
                                with st.spinner("Updating face embeddings..."):
                                    train_res = train_model(
                                        verbose=False,
                                        detector=detector_cached,
                                        sface=sface_cached,
                                    )
                                if train_res["ok"]:
                                    st.session_state["enroll_feedback"] = (
                                        "success",
                                        f"Saved {saved_count} sample(s) for {final_name} ({roll_clean}). {train_res['message']}",
                                    )
                                else:
                                    st.session_state["enroll_feedback"] = ("warning", train_res["message"])
                                st.rerun()

            if st.button("Retrain Recognition Model"):
                with st.spinner("Training face embeddings..."):
                    result = train_model(verbose=False, detector=detector_cached, sface=sface_cached)
                if result["ok"]:
                    st.session_state["enroll_feedback"] = ("success", result["message"])
                    st.rerun()
                else:
                    st.warning(result["message"])
            st.caption("You can also capture 40 timed samples from your terminal with `python register_student.py`.")

            if students:
                roster_html = []
                for label_id, roll_no, name, registered_on in students:
                    is_present = label_id in present_label_ids
                    sessions = sum(1 for r in all_rows if r[0] == label_id)
                    samples = _sample_count(label_id, roll_no)
                    roster_html.append(
                        build_student_row_html(
                            name=name,
                            meta=f"Roll No: {roll_no} · ID #{label_id} · Enrolled {registered_on[:10]}",
                            status_label="Present" if is_present else "Absent",
                            status_tone="present" if is_present else "absent",
                            extra_pills=[
                                f"{samples} sample{'s' if samples != 1 else ''}",
                                f"{sessions} session{'s' if sessions != 1 else ''}",
                            ],
                        )
                    )
                render_panel("Enrolled Student Roster", f"{total_students} total", "", "".join(roster_html))

                with st.expander("Manage Enrolled Students (Edit / Delete)"):
                    options = {f"{name} (Roll {roll_no}, ID #{lid})": (lid, roll_no, name) for lid, roll_no, name, _ in students}
                    selected_label = st.selectbox("Select student", list(options.keys()))
                    sel_id, sel_roll, sel_name = options[selected_label]

                    new_roll = st.text_input("Roll Number", value=sel_roll, key=f"roll_{sel_id}")
                    new_name = st.text_input("Full Name", value=sel_name, key=f"name_{sel_id}")

                    c1, c2 = st.columns(2)
                    with c1:
                        if st.button("Save Changes", key=f"save_{sel_id}", type="primary"):
                            if not new_roll.strip() or not new_name.strip():
                                st.error("Roll number and name cannot be empty.")
                            else:
                                try:
                                    old_dir = os.path.join(DATASET_DIR, f"{sel_id}_{sel_roll}")
                                    new_dir = os.path.join(DATASET_DIR, f"{sel_id}_{new_roll.strip()}")
                                    update_student(sel_id, new_roll, new_name)
                                    if old_dir != new_dir and os.path.isdir(old_dir):
                                        os.rename(old_dir, new_dir)
                                    st.session_state["enroll_feedback"] = (
                                        "success",
                                        "Student updated. Click 'Retrain Recognition Model' to update labels.",
                                    )
                                    st.rerun()
                                except sqlite3.IntegrityError:
                                    st.error("Another student already has that roll number.")
                    with c2:
                        if st.button("Delete Student", key=f"del_{sel_id}"):
                            delete_student(sel_id)
                            student_dir = os.path.join(DATASET_DIR, f"{sel_id}_{sel_roll}")
                            if os.path.isdir(student_dir):
                                shutil.rmtree(student_dir, ignore_errors=True)
                            st.session_state["enroll_feedback"] = (
                                "warning",
                                "Student deleted. Click 'Retrain Recognition Model' to refresh the model.",
                            )
                            st.rerun()

                df_students = pd.DataFrame(students, columns=["Label ID", "Roll No", "Name", "Registered On"])
                st.download_button(
                    "Download Student Roster CSV",
                    df_students.to_csv(index=False).encode("utf-8"),
                    file_name="students.csv",
                    mime="text/csv",
                )
            else:
                st.info("No students enrolled yet. Enroll a student above or run `python register_student.py`.")
