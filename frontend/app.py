import streamlit as st
import requests

# Backend URL
BACKEND_URL = "https://ragpdfreader-2.onrender.com"

st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon="📄",
    layout="centered"
)

st.title("📄 Chat with your PDF")
st.write("Upload a PDF and ask questions about it.")

# ----------------------------
# Session State
# ----------------------------
if "document_name" not in st.session_state:
    st.session_state.document_name = None

# ----------------------------
# Upload Section
# ----------------------------
uploaded_file = st.file_uploader(
    "Choose a PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    if st.button("Upload PDF"):

        files = {
            "file": (
                uploaded_file.name,
                uploaded_file,
                "application/pdf"
            )
        }

        with st.spinner("Uploading PDF..."):

            response = requests.post(
                f"{BACKEND_URL}/upload",
                files=files
            )

        if response.status_code == 200:

            data = response.json()

            st.session_state.document_name = data["document"]

            st.success(f"Uploaded: {data['document']}")

        else:
            st.error("Upload failed.")

# ----------------------------
# Chat Section
# ----------------------------
if st.session_state.document_name:

    st.divider()

    st.subheader("Ask a question")

    question = st.text_input(
        "Question"
    )

    if st.button("Ask"):

        if question.strip():

            payload = {
                "document": st.session_state.document_name,
                "question": question
            }

            with st.spinner("Thinking..."):

                response = requests.post(
                    f"{BACKEND_URL}/ask",
                    json=payload
                )

            if response.status_code == 200:

                answer = response.json()["answer"]

                st.markdown("### Answer")

                st.write(answer)

            else:

                st.error("Something went wrong.")