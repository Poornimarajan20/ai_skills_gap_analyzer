import streamlit as st
from google import genai
from groq import Groq
import os
import fitz  # PyMuPDF
import PIL.Image
import io
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="Skills Gap Analyzer",
    page_icon="🧠"
)

gemini = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

groq = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

def extract_resume(image_path):
    image = PIL.Image.open(image_path)
    response = gemini.models.generate_content(
        model="gemini-2.5-flash",
        contents=[
            """Extract all information from 
this resume. List:
- Name
- Skills
- Education
- Experience
- Tools/Technologies known
Be detailed and thorough.""",
            image
        ]
    )
    return response.text

def analyze_gap(resume_text, job_description):
    response = groq.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": "You are an expert career coach and HR professional."
            },
            {
                "role": "user",
                "content": f"""Compare this resume with the job description.

RESUME:
{resume_text}

JOB DESCRIPTION:
{job_description}

Provide analysis in this EXACT format:

✅ MATCHING SKILLS:
(list skills candidate has that job needs)

❌ MISSING SKILLS:
(list skills job needs that candidate lacks)

📊 MATCH SCORE: X/100

🗓️ WEEK BY WEEK LEARNING PLAN:
Week 1: (what to learn)
Week 2: (what to learn)
Week 3: (what to learn)
Week 4: (what to learn)

💡 TOP 3 RESOURCES:
(best free websites/courses to learn missing skills)

🎯 FINAL ADVICE:
(one paragraph honest advice)"""
            }
        ]
    )
    return response.choices[0].message.content

st.title("🧠 AI Skills Gap Analyzer")
st.subheader(
    "Upload resume + paste job description"
    " → Know exactly what to learn!"
)

col1, col2 = st.columns(2)

with col1:
    st.subheader("📄 Your Resume")
    uploaded_file = st.file_uploader(
        "Upload resume (PDF or Image)",
        type=["jpg", "jpeg", "png", "pdf"]
    )

with col2:
    st.subheader("💼 Job Description")
    job_desc = st.text_area(
        "Paste job description here",
        height=300,
        placeholder="Paste the full job description..."
    )

if uploaded_file and job_desc:

    if uploaded_file.name.endswith(".pdf"):
        pdf_bytes = uploaded_file.read()
        pdf_doc = fitz.open(
            stream=pdf_bytes,
            filetype="pdf"
        )
        page = pdf_doc[0]
        pix = page.get_pixmap()
        img_bytes = pix.tobytes("jpeg")
        img = PIL.Image.open(io.BytesIO(img_bytes))
        st.image(img, width=300)
        img.save("temp_resume.jpg")
    else:
        st.image(uploaded_file, width=300)
        with open("temp_resume.jpg", "wb") as f:
            f.write(uploaded_file.getbuffer())

    if st.button("🔍 Analyze My Skills Gap!"):
        with st.spinner(
            "AI is analyzing your profile..."
        ):
            try:
                resume_text = extract_resume(
                    "temp_resume.jpg"
                )
                result = analyze_gap(
                    resume_text,
                    job_desc
                )
                st.success("✅ Analysis Complete!")
                st.subheader(
                    "📊 Your Skills Gap Report:"
                )
                st.write(result)
                st.download_button(
                    "⬇️ Download Report",
                    result,
                    "skills_gap_report.txt"
                )
            except Exception as e:
                st.error(f"Error: {str(e)}")
else:
    st.info(
        "👆 Upload your resume AND "
        "paste a job description to start!"
    )