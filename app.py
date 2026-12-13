import streamlit as st
import joblib
import pandas as pd
from google import genai
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Gemini Model Setting
GEMINI_MODEL = "gemini-3.5-flash-lite"

# Page settings
st.set_page_config(page_title="AI Career Guidance System", page_icon="🚀", layout="centered")

# Vibrant Multi-Color Cyberpunk AI Theme CSS (Including Dark File Uploader)
st.markdown("""
<style>
/* Multi-Color Deep Space Gradient Background */
.stApp {
    background: linear-gradient(135deg, #090d16 0%, #1e1b4b 45%, #311042 80%, #0f172a 100%);
    color: #ffffff;
}

/* Main Title Gradient Effect */
h1 {
    background: linear-gradient(90deg, #38bdf8, #a855f7, #ec4899);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-weight: 800 !important;
}

/* Section Subheadings Neon Cyan Glow */
h2, h3 {
    color: #38bdf8 !important;
    text-shadow: 0 0 10px rgba(56, 189, 248, 0.3);
}

/* Labels, paragraphs, and spans in crisp white */
label, .stMarkdown, p, li, span, small {
    color: #f8fafc !important;
}

/* Dark Slate Text Inputs & Text Areas */
input, textarea, div[data-baseweb="input"], div[data-baseweb="base-input"], div[data-baseweb="textarea"] {
    background-color: #131c31 !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    border: 1.5px solid #8b5cf6 !important;
    border-radius: 10px !important;
}

input::placeholder, textarea::placeholder {
    color: #94a3b8 !important;
    -webkit-text-fill-color: #94a3b8 !important;
}

/* Fix White File Uploader Dropzone & Browse Button */
[data-testid="stFileUploader"],
[data-testid="stFileUploaderDropzone"],
section[data-testid="stFileUploaderDropzone"] {
    background-color: #131c31 !important;
    color: #ffffff !important;
    border: 2px dashed #38bdf8 !important;
    border-radius: 12px !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background: linear-gradient(90deg, #38bdf8, #6366f1) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: bold !important;
}

/* Metric Cards (Top 3 Careers & ATS Score) */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(30, 41, 59, 0.9), rgba(49, 16, 66, 0.8)) !important;
    border: 1px solid #ec4899 !important;
    border-radius: 14px !important;
    padding: 15px !important;
    box-shadow: 0 4px 15px rgba(236, 72, 153, 0.25) !important;
}
[data-testid="stMetricValue"] {
    color: #34d399 !important;
    font-weight: bold !important;
}

/* Alert boxes (Success/Warning/Info) */
[data-testid="stAlert"] {
    background-color: #131c31 !important;
    color: #ffffff !important;
    border-left: 5px solid #10b981 !important;
    border-radius: 10px !important;
}

/* Sidebar Theme */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #090d16 0%, #1e1b4b 100%) !important;
    border-right: 1px solid #6366f1 !important;
}

/* Primary & Download Buttons */
.stButton>button, .stDownloadButton>button {
    background: linear-gradient(90deg, #6366f1 0%, #a855f7 50%, #ec4899 100%) !important;
    color: #ffffff !important;
    border-radius: 12px !important;
    border: none !important;
    padding: 10px 26px !important;
    font-weight: bold !important;
    box-shadow: 0 4px 15px rgba(168, 85, 247, 0.4) !important;
    transition: 0.3s ease !important;
}
.stButton>button:hover, .stDownloadButton>button:hover {
    transform: scale(1.02) !important;
    box-shadow: 0 6px 20px rgba(236, 72, 153, 0.6) !important;
}

/* Colorful Divider */
hr {
    border: none !important;
    height: 2px !important;
    background: linear-gradient(90deg, #38bdf8, #a855f7, #ec4899) !important;
}
</style>
""", unsafe_allow_html=True)

# Load saved ML model
model = joblib.load("career_model.pkl")

# Initialize session state
if "top_career" not in st.session_state:
    st.session_state.top_career = None
if "interview_questions" not in st.session_state:
    st.session_state.interview_questions = ""
if "resume_text" not in st.session_state:
    st.session_state.resume_text = ""

# Required skills mapping per role
ROLE_REQUIREMENTS = {
    "Data Scientist": [1, 1, 1, 0, 1],
    "ML Engineer": [1, 1, 1, 0, 1],
    "Data Analyst": [1, 1, 0, 0, 1],
    "Web Developer": [0, 1, 0, 1, 1],
    "Full Stack Developer": [1, 1, 0, 1, 1],
    "Product / Business Analyst": [0, 1, 0, 0, 1],
}

# Function 1: Extract text from PDF
def extract_text_from_pdf(uploaded_file):
    reader = PyPDF2.PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted
    return text.lower()

# Function 2: Calculate ATS Match Score using TF-IDF + Cosine Similarity
def calculate_ats_score(resume_txt, job_desc_txt):
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform([resume_txt, job_desc_txt.lower()])
    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return round(similarity * 100, 1)

st.title("🚀 AI Career Guidance System")
st.write("Hybrid AI Platform: Random Forest Career Prediction, Cosine Similarity ATS Matcher, and Gemini 3.5 flash- lite AI Mentor.")

# Sidebar Gemini API Key Input
api_key = st.sidebar.text_input("🔑 Enter your Gemini API Key:", type="password")
st.sidebar.markdown("[Get a Free API Key from Google AI Studio](https://google.com)")

# Step 1: PDF Resume Upload Section
st.subheader("1. Upload Your Resume (Optional)")
uploaded_resume = st.file_uploader("Upload your Resume in PDF format", type=["pdf"])

detected_python = False
detected_sql = False
detected_math = False
detected_web = False
detected_comm = False

if uploaded_resume is not None:
    resume_text = extract_text_from_pdf(uploaded_resume)
    st.session_state.resume_text = resume_text
    st.success("✅ Resume parsed successfully! Detected skills have been auto-selected below:")

    if any(word in resume_text for word in ["python", "pandas", "numpy", "machine learning"]):
        detected_python = True
    if any(word in resume_text for word in ["sql", "mysql", "postgresql", "database", "mongodb"]):
        detected_sql = True
    if any(word in resume_text for word in ["math", "statistics", "probability", "calculus", "linear algebra"]):
        detected_math = True
    if any(word in resume_text for word in ["html", "css", "javascript", "react", "web development", "node"]):
        detected_web = True
    if any(word in resume_text for word in ["communication", "leadership", "presentation", "teamwork", "public speaking"]):
        detected_comm = True

# Step 2: Skill Checkboxes
st.subheader("2. Verify Your Current Skills:")
col1, col2 = st.columns(2)

with col1:
    python_skill = 1 if st.checkbox("🐍 Python Programming", value=detected_python) else 0
    sql_skill = 1 if st.checkbox("🗄️ SQL & Databases", value=detected_sql) else 0
    math_skill = 1 if st.checkbox("📐 Math & Statistics", value=detected_math) else 0

with col2:
    web_skill = 1 if st.checkbox("🌐 Web Development (HTML/CSS/JS)", value=detected_web) else 0
    comm_skill = 1 if st.checkbox("🎤 Communication & Presentation", value=detected_comm) else 0

# Step 3: Predict Career & Show Dashboard
if st.button("✨ Predict Career & View Dashboard"):
    skill_names = ["Python", "SQL", "Math_Stats", "Web_Dev", "Communication"]
    user_skills = [python_skill, sql_skill, math_skill, web_skill, comm_skill]
    input_data = pd.DataFrame([user_skills], columns=skill_names)
    
    probabilities = model.predict_proba(input_data)[0]
    classes = model.classes_
    career_scores = sorted(zip(classes, probabilities), key=lambda x: x[1], reverse=True)
    top_career, top_prob = career_scores[0]

    st.session_state.top_career = top_career

    st.success(f"🎯 #1 Recommended Career: **{top_career}** (ML Match Score: **{top_prob * 100:.1f}%**)")

    # Top 3 Career Matches
    st.subheader("🏆 Top 3 Career Matches (Random Forest ML)")
    m_col1, m_col2, m_col3 = st.columns(3)
    for col, (role, prob) in zip([m_col1, m_col2, m_col3], career_scores[:3]):
        col.metric(label=role, value=f"{prob * 100:.1f}%")

    # Visual Skill-Gap Bar Chart
    st.subheader(f"📊 Skill-Gap Analysis: You vs. {top_career}")
    required_skills = ROLE_REQUIREMENTS.get(top_career, [1, 1, 1, 1, 1])
    chart_df = pd.DataFrame({
        "Your Current Skills": user_skills,
        "Required Skills": required_skills
    }, index=["Python", "SQL", "Math & Stats", "Web Dev", "Communication"])
    st.bar_chart(chart_df, color=["#38bdf8", "#ec4899"])

    # Gemini AI Roadmap + Download Button
    if api_key:
        with st.spinner("Gemini 3.5 is generating your personalized learning roadmap..."):
            try:
                client = genai.Client(api_key=api_key)
                selected_skills = [name for name, val in zip(skill_names, user_skills) if val == 1]
                skills_text = ", ".join(selected_skills) if selected_skills else "None (Complete Beginner)"

                prompt = (
                    f"A student wants to become a {top_career}. "
                    f"Their current skills are: {skills_text}. "
                    f"Provide a clear, practical 4-week study roadmap, top 3 missing skills to learn, "
                    f"and 2 strong project ideas for their resume. Keep it concise and motivating."
                )
                response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
                roadmap_text = response.text

                st.subheader(f"📅 4-Week AI Learning Roadmap for {top_career}")
                st.markdown(roadmap_text)

                st.download_button(
                    label="📥 Download Career Roadmap (.txt)",
                    data=f"Target Career: {top_career}\nMatch Score: {top_prob * 100:.1f}%\n\n{roadmap_text}",
                    file_name=f"{top_career.replace(' ', '_')}_Roadmap.txt",
                    mime="text/plain"
                )
            except Exception as e:
                st.error(f"API Error: {e}")
    else:
        st.warning("⚠️ Please enter your free Gemini API key in the left sidebar to generate the AI roadmap.")

# Step 4: Job Description (JD) ATS Match Checker
st.divider()
st.subheader("📄 Job Description (JD) ATS Match Checker")
st.write("Paste any job description below to calculate your resume match score and discover missing keywords.")

job_description = st.text_area(
    "Paste Job Description here:",
    height=120,
    placeholder="Example: Looking for a Data Scientist skilled in Python, SQL, Machine Learning, Statistics, and Deep Learning..."
)

if st.button("🔍 Check ATS Match Score"):
    if not st.session_state.resume_text:
        st.warning("⚠️ Please upload your PDF Resume in Step 1 first!")
    elif not job_description.strip():
        st.warning("⚠️ Please paste a Job Description first!")
    else:
        ats_score = calculate_ats_score(st.session_state.resume_text, job_description)
        st.metric(label="ATS Cosine Similarity Match Score", value=f"{ats_score}%")

        if api_key:
            with st.spinner("AI is analyzing missing keywords and resume improvements..."):
                try:
                    client = genai.Client(api_key=api_key)
                    ats_prompt = (
                        f"Compare this resume text:\n{st.session_state.resume_text}\n\n"
                        f"With this Job Description:\n{job_description}\n\n"
                        f"The TF-IDF Cosine Similarity score is {ats_score}%. "
                        f"List the top 5 missing keywords from the resume and give 3 quick bullet points on how to improve the resume for this job."
                    )
                    ats_res = client.models.generate_content(model=GEMINI_MODEL, contents=ats_prompt)
                    st.markdown(ats_res.text)
                except Exception as e:
                    st.error(f"Error: {e}")

# Step 5: AI Mock Interviewer Section
st.divider()
active_role = st.session_state.top_career if st.session_state.top_career else "Software / Data Engineer"
st.subheader(f"🎙️ AI Mock Interviewer ({active_role})")
st.write("Generate AI interview questions OR write/paste your own custom questions below to practice!")

if st.button("🤖 Generate 3 AI Interview Questions"):
    if not api_key:
        st.warning("⚠️ Please enter your Gemini API key in the sidebar first.")
    else:
        with st.spinner("AI interviewer is preparing your questions..."):
            try:
                client = genai.Client(api_key=api_key)
                q_prompt = (
                    f"Ask 3 practical, beginner-to-intermediate technical & scenario interview questions "
                    f"for a {active_role} role. Number them 1, 2, and 3 clearly. Do not provide answers."
                )
                q_res = client.models.generate_content(model=GEMINI_MODEL, contents=q_prompt)
                st.session_state.interview_questions = q_res.text
            except Exception as e:
                st.error(f"Error: {e}")

interview_q_box = st.text_area(
    "📝 Interview Questions (Type your own custom questions or edit AI-generated ones):",
    value=st.session_state.interview_questions,
    height=130,
    placeholder="Example: 1. What is overfitting in Machine Learning and how do you prevent it?"
)

user_answers = st.text_area(
    "✍️ Write Your Answers Here:",
    height=150,
    placeholder="1. My answer..."
)

if st.button("🚀 Submit Answers & Get AI Feedback"):
    if not interview_q_box.strip():
        st.warning("⚠️ Please write an interview question or generate questions using AI first!")
    elif not user_answers.strip():
        st.warning("⚠️ Please write your answer before submitting!")
    elif not api_key:
        st.warning("⚠️ Please enter your Gemini API key in the sidebar.")
    else:
        with st.spinner("AI is evaluating your answers..."):
            try:
                client = genai.Client(api_key=api_key)
                eval_prompt = (
                    f"You are an expert technical interviewer for a {active_role} position.\n"
                    f"Questions asked:\n{interview_q_box}\n\n"
                    f"Candidate's Answers:\n{user_answers}\n\n"
                    f"Evaluate each answer briefly, give an overall score out of 10, "
                    f"and provide 2 actionable tips to improve their interview performance."
                )
                eval_res = client.models.generate_content(model=GEMINI_MODEL, contents=eval_prompt)
                st.subheader("📝 AI Interview Evaluation & Score")
                st.markdown(eval_res.text)
            except Exception as e:
                st.error(f"Error: {e}")


                  