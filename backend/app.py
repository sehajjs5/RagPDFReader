from fastapi import FastAPI, Query, UploadFile, File
from pydantic import BaseModel
from rag_agent import PDFRagAgent
import os
import shutil

class QuestionRequest(BaseModel):
    document: str
    question: str
 
UPLOAD_FOLDER = "uploads"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = FastAPI()

agents = {}

@app.post("/ask")
def ask(request: QuestionRequest):

    agent = agents.get(request.document)

    if agent is None:
        return {
            "error": "Document not uploaded."
        }

    answer = agent.ask(request.question)

    return {
        "answer": answer
    }

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
        
    agent = PDFRagAgent(file_path)

    agents[file.filename] = agent

    return {
        "message": "Ready",
        "document": file.filename
    }