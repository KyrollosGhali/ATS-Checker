import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
import os
from langchain_core.prompts import HumanMessagePromptTemplate, SystemMessagePromptTemplate, ChatPromptTemplate
import docx2txt
import PyPDF2
import getpass
# --- Page Config ---
st.set_page_config(page_title="Resume Rating App", layout="centered")
st.title("Resume Rating & HR Fit Analysis")


# Extract text from uploaded CV
def extract_text(file):
    if file.type == "application/pdf":
        reader = PyPDF2.PdfReader(file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text

    elif file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        return docx2txt.process(file)

    elif file.type == "text/plain":
        return str(file.read(), "utf-8")

    return ""


# Groq API Key
os.environ["GROQ_API_KEY"] = getpass.getpass("Enter your GROQ API key: ")

# Chain Creator Function
def chain_creator(system_message: str, human_message: str, model_name: str, API_key: str):

    messages = [
        SystemMessagePromptTemplate.from_template(system_message),
        HumanMessagePromptTemplate.from_template(human_message)
    ]

    prompt_template = ChatPromptTemplate.from_messages(messages=messages)
    chat_model = ChatGroq(model=model_name)
    parser = StrOutputParser()

    return prompt_template | chat_model | parser


# Upload CV
uploaded_file = st.file_uploader("Upload a CV (PDF, DOCX, TXT)", type=['pdf', 'docx', 'txt'])
# Paste Job Description
# ------------------------------------------------------------
st.subheader("Paste Job Description")
job_description = st.text_area(
    "Enter the job description here:",
    height=200,
    placeholder="Paste the job description the resume should be evaluated against..."
)



# Only run analysis when BOTH CV + job description exist

if uploaded_file and job_description.strip():

    resume_text = extract_text(uploaded_file)

    # --- Define Chains ---
    educational_prompt = "You are an HR expert. Check the education only and tell me the specialization only."
    chain_educational = chain_creator(
        system_message=educational_prompt,
        human_message="{text}",
        model_name='llama-3.1-8b-instant',
        API_key=os.environ["GROQ_API_KEY"]
    )

    experience_prompt = "You are an HR expert. Check the experience only and tell me the total years of experience in each field. Don't add notes."
    chain_experience = chain_creator(
        system_message=experience_prompt,
        human_message="{text}",
        model_name='llama-3.1-8b-instant',
        API_key=os.environ["GROQ_API_KEY"]
    )

    projects_prompt = "You are an HR expert. Check the projects only and return the project names with rating them from 1 to 5."
    chain_projects = chain_creator(
        system_message=projects_prompt,
        human_message="{text}",
        model_name='llama-3.1-8b-instant',
        API_key=os.environ["GROQ_API_KEY"]
    )

    HR_Prompt = (
        "You are an HR expert. You will receive an educational background, work experience, and project details "
        "from a resume. Your task is to evaluate the candidate based on the following criteria: {job_criteria} "
        "and provide a rating from 1 to 5 with a short explanation."
    )
    chain_HR = chain_creator(
        system_message=HR_Prompt,
        human_message="Educational Background: {education}\nWork Experience: {experience}\nProject Details: {projects}",
        model_name='llama-3.1-8b-instant',
        API_key=os.environ["GROQ_API_KEY"]
    )

    # Run all chains
    with st.spinner("Analyzing Education, Experience, and Projects..."):
        education_summary = chain_educational.invoke({"text": resume_text})
        experience_summary = chain_experience.invoke({"text": resume_text})
        projects_summary = chain_projects.invoke({"text": resume_text})

        final_hr_rating = chain_HR.invoke({
            "education": education_summary,
            "experience": experience_summary,
            "projects": projects_summary,
            "job_criteria": job_description
        })

    # Display Results
    st.success("CV Analysis Complete")

    st.subheader("Education Summary")
    st.write(education_summary)

    st.subheader("Experience Summary")
    st.write(experience_summary)

    st.subheader("Projects Summary")
    st.write(projects_summary)

    st.subheader("Final HR Rating")
    st.write(final_hr_rating)

else:
    st.info("Please upload a CV and paste a job description to start the analysis.")
