
import streamlit as st
import pandas as pd
import time
from pathlib import Path

from adaptive_engine import (
    predict_learning_level,
    get_recommendation,
    get_questions
)

# --------------------------------------------------
# 1. APPLICATION CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AI Adaptive Learning Assistant",
    page_icon="📘",
    layout="wide"
)

st.title("AI-Based Adaptive Learning Assistant")

st.write(
    "An intelligent learning application that adapts "
    "to student performance and interaction behavior."
)

# --------------------------------------------------
# 2. DATA STORAGE
# --------------------------------------------------

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

FILE_PATH = DATA_DIR / "student_interactions.csv"

# --------------------------------------------------
# 3. SESSION STATE
# --------------------------------------------------

defaults = {
    "student": "",
    "difficulty": "Beginner",
    "history": [],
    "question_index": 0,
    "hints": 0,
    "show_hint": False,
    "answered": False,
    "feedback": "",
    "questions": get_questions("Beginner"),
    "start_time": time.time()
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value

# --------------------------------------------------
# 4. SIDEBAR
# --------------------------------------------------

st.sidebar.header("Student Profile")

student = st.sidebar.text_input(
    "Enter Student Name",
    value=st.session_state.student
)

st.session_state.student = student

subject = st.sidebar.selectbox(
    "Select Subject",
    [
        "Python Programming",
        "Data Analytics",
        "Machine Learning"
    ]
)

st.sidebar.metric(
    "Current Learning Level",
    st.session_state.difficulty
)

if not student:

    st.info("Please enter your name to start learning.")

    st.stop()

# --------------------------------------------------
# 5. PERFORMANCE CALCULATIONS
# --------------------------------------------------

history = st.session_state.history

total = len(history)

correct = sum(
    item["correct"] for item in history
)

accuracy = (
    correct / total * 100
    if total > 0 else 0
)

total_hints = sum(
    item["hints"]
    for item in history
)

average_time = (
    sum(item["response_time"] for item in history) / total
    if total > 0 else 0
)

# --------------------------------------------------
# 6. DASHBOARD
# --------------------------------------------------

st.header("Student Performance Dashboard")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Questions Answered",
    total
)

col2.metric(
    "Accuracy",
    f"{accuracy:.1f}%"
)

col3.metric(
    "Hints Used",
    total_hints
)

col4.metric(
    "Average Response Time",
    f"{average_time:.1f}s" if total else "N/A"
)

st.divider()

# --------------------------------------------------
# 7. QUIZ INTERFACE
# --------------------------------------------------

st.header("Adaptive Learning Quiz")

questions = st.session_state.questions

index = st.session_state.question_index

if index >= len(questions):

    st.success("Practice session completed!")

    if st.button("Start New Practice Session"):

        st.session_state.question_index = 0

        st.session_state.questions = get_questions(
            st.session_state.difficulty
        )

        st.session_state.hints = 0
        st.session_state.answered = False
        st.session_state.show_hint = False

        st.rerun()

else:

    question = questions[index]

    st.subheader(
        f"Question {index + 1} of {len(questions)}"
    )

    st.write(question["question"])

    answer = st.radio(
        "Select your answer:",
        question["options"],
        index=None,
        key=f"answer_{index}_{total}"
    )

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "Show Hint",
            disabled=st.session_state.answered
        ):

            st.session_state.hints += 1
            st.session_state.show_hint = True

    with col2:

        submit = st.button(
            "Submit Answer",
            type="primary",
            disabled=(
                answer is None or
                st.session_state.answered
            )
        )

    if st.session_state.show_hint:

        st.info(
            "Hint: " + question["hint"]
        )

    if submit:

        is_correct = (
            answer == question["answer"]
        )

        feedback = (
            "Correct! Excellent work."
            if is_correct
            else "Incorrect. Correct answer: " + question["answer"]
        )

        st.session_state.feedback = feedback
        st.session_state.answered = True

        response_time = time.time() - st.session_state.start_time

        record = {

            "student": student,

            "subject": subject,

            "score": 100 if is_correct else 0,

            "correct": is_correct,

            "response_time": round(response_time, 2),

            "hints": st.session_state.hints,

            "difficulty": st.session_state.difficulty

        }

        st.session_state.history.append(record)

        # ------------------------------------------
        # SAVE INTERACTION DATA
        # ------------------------------------------

        df = pd.DataFrame([record])

        if FILE_PATH.exists():

            df.to_csv(
                FILE_PATH,
                mode="a",
                header=False,
                index=False
            )

        else:

            df.to_csv(
                FILE_PATH,
                index=False
            )

        # ------------------------------------------
        # AI ADAPTATION
        # ------------------------------------------

        recent = st.session_state.history[-5:]

        recent_accuracy = (
            sum(item["score"] for item in recent)
            / len(recent)
        )

        recent_hints = (
            sum(item["hints"] for item in recent)
            / len(recent)
        )

        recent_time = (
            sum(item["response_time"] for item in recent)
            / len(recent)
        )

        new_level = predict_learning_level(
            recent_accuracy,
            recent_hints,
            recent_time
        )

        st.session_state.difficulty = new_level

        st.rerun()

    if st.session_state.answered:

        st.success(st.session_state.feedback)

        if st.button("Next Question"):

            st.session_state.question_index += 1

            st.session_state.hints = 0
            st.session_state.show_hint = False
            st.session_state.answered = False

            st.session_state.questions = get_questions(
                st.session_state.difficulty
            )

            st.session_state.start_time = time.time()

            st.rerun()

# --------------------------------------------------
# 8. PERSONALIZED RECOMMENDATIONS
# --------------------------------------------------

st.divider()

st.header("AI-Based Personalized Recommendations")

level = st.session_state.difficulty

st.subheader(
    "Recommended Learning Level: " + level
)

recommendation = get_recommendation(level)

st.info(recommendation)

# --------------------------------------------------
# 9. ADAPTIVE SYSTEM EXPLANATION
# --------------------------------------------------

st.header("Adaptive System Behavior")

st.write("""
The application evaluates recent student interactions
and automatically changes the next learning level.

The system uses:

1. Student quiz accuracy.
2. Number of hints requested.
3. Average response time.
4. Previous interaction history.

A machine learning Decision Tree Classifier
predicts the next appropriate learning level.
""")

# --------------------------------------------------
# 10. PERFORMANCE VISUALIZATION
# --------------------------------------------------

if history:

    st.header("Learning Progress")

    history_df = pd.DataFrame(history)

    st.line_chart(
        history_df["score"],
        x_label="Question",
        y_label="Score"
    )

    st.subheader("Interaction History")

    st.dataframe(
        history_df,
        use_container_width=True
    )

# --------------------------------------------------
# 11. PROJECT LIMITATION
# --------------------------------------------------

st.caption(
    "Educational prototype: The machine learning model "
    "uses synthetic training examples. Its predictions "
    "are demonstrations, not validated educational assessments."
)