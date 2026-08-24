"""
main.py
========
MediGuide backend - FastAPI service providing:
  1. Drug interaction checking + search (offline CSV lookup)
  2. Medical document Q&A via RAG (upload docs -> embed -> retrieve -> LLM answer)
  3. Health checks, CORS, and structured error handling for production readiness

RUN:
    uvicorn main:app --reload --port 8000

Then open http://localhost:8000/docs for interactive Swagger UI - this is
the easiest way to test every endpoint without writing any client code.
"""

import os
import csv
import tempfile
from typing import List, Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

# ---------------------------------------------------------------------------
# APP SETUP
# ---------------------------------------------------------------------------
app = FastAPI(
    title="MediGuide API",
    description="Offline drug-interaction checking + medical document Q&A (RAG).",
    version="1.0.0",
)

# WHY CORS: without this, a browser-based frontend (like our Streamlit app,
# or any web frontend running on a different port/origin) would be BLOCKED
# by the browser's same-origin security policy from calling this API.
# CORSMiddleware explicitly tells the browser "it's OK for these origins to
# call me." allow_origins=["*"] is permissive (fine for a demo/project);
# in a real production system you'd list exact allowed domains instead.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# GLOBAL STATE (simple in-memory store, fine for a demo project)
# ---------------------------------------------------------------------------
INTERACTIONS_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "drug_interactions.csv")

_interactions_cache: List[dict] = []
_vectorstore: Optional[FAISS] = None
_embedding_model: Optional[HuggingFaceEmbeddings] = None
_llm: Optional[ChatGroq] = None


def load_interactions():
    """Loads the CSV drug-interaction dataset into memory once at startup."""
    global _interactions_cache
    rows = []
    with open(INTERACTIONS_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    _interactions_cache = rows


def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"},
        )
    return _embedding_model


def get_llm():
    global _llm
    if _llm is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY not set. Add it to your .env file.")
        _llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
    return _llm


@app.on_event("startup")
def on_startup():
    load_interactions()


# ---------------------------------------------------------------------------
# HEALTH CHECK
# ---------------------------------------------------------------------------
# WHY THIS MATTERS: in any real deployment, a load balancer, container
# orchestrator (e.g. Kubernetes), or uptime monitor needs a fast, dependency-
# light endpoint to check "is this service alive." This is a production-
# readiness convention, not just a nice-to-have.

@app.get("/health", tags=["System"])
def health_check():
    return {
        "status": "ok",
        "interactions_loaded": len(_interactions_cache),
        "vectorstore_ready": _vectorstore is not None,
    }


# ---------------------------------------------------------------------------
# DRUG INTERACTION ENDPOINTS
# ---------------------------------------------------------------------------
class InteractionCheckRequest(BaseModel):
    drug_a: str
    drug_b: str


class InteractionResult(BaseModel):
    drug_a: str
    drug_b: str
    severity: str
    description: str


@app.post("/interactions/check", response_model=dict, tags=["Drug Interactions"])
def check_interaction(payload: InteractionCheckRequest):
    """
    Checks whether two named drugs have a known interaction in the dataset.
    Matching is case-insensitive and checks both (A,B) and (B,A) orderings,
    since interactions are symmetric (Warfarin+Aspirin == Aspirin+Warfarin).
    """
    a = payload.drug_a.strip().lower()
    b = payload.drug_b.strip().lower()

    if not a or not b:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Both drug_a and drug_b must be non-empty.",
        )

    for row in _interactions_cache:
        row_a = row["drug_a"].strip().lower()
        row_b = row["drug_b"].strip().lower()
        if (row_a == a and row_b == b) or (row_a == b and row_b == a):
            return {
                "found": True,
                "interaction": {
                    "drug_a": row["drug_a"],
                    "drug_b": row["drug_b"],
                    "severity": row["severity"],
                    "description": row["description"],
                },
            }

    return {
        "found": False,
        "message": f"No known interaction found between '{payload.drug_a}' and '{payload.drug_b}' in this dataset.",
    }


@app.get("/interactions/search", tags=["Drug Interactions"])
def search_interactions(drug: str):
    """
    Returns every known interaction involving a given drug name (partial,
    case-insensitive match) - useful for "what does this drug interact with?"
    """
    if not drug.strip():
        raise HTTPException(status_code=400, detail="Query parameter 'drug' is required.")

    query = drug.strip().lower()
    matches = [
        row for row in _interactions_cache
        if query in row["drug_a"].lower() or query in row["drug_b"].lower()
    ]

    return {"query": drug, "count": len(matches), "results": matches}


# ---------------------------------------------------------------------------
# MEDICAL DOCUMENT Q&A (RAG) ENDPOINTS
# ---------------------------------------------------------------------------
@app.post("/qa/upload", tags=["Medical Q&A"])
async def upload_medical_document(file: UploadFile = File(...)):
    """
    Uploads a medical PDF, chunks it, embeds it, and adds it to the FAISS
    vector store used for the /qa/ask endpoint. Same ingestion pattern as
    the DocMind project: PDF -> pages -> chunks -> embeddings -> FAISS.
    """
    global _vectorstore

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    try:
        contents = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(contents)
            tmp_path = tmp.name

        loader = PyPDFLoader(tmp_path)
        pages = loader.load()
        for page in pages:
            page.metadata["source"] = file.filename

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(pages)

        embedding_model = get_embedding_model()
        if _vectorstore is None:
            _vectorstore = FAISS.from_documents(chunks, embedding_model)
        else:
            _vectorstore.add_documents(chunks)

        os.unlink(tmp_path)

        return {
            "filename": file.filename,
            "pages_processed": len(pages),
            "chunks_created": len(chunks),
        }
    except Exception as e:
        # STRUCTURED ERROR HANDLING: instead of letting an unhandled
        # exception crash with a raw 500 stack trace, we catch it and
        # return a clean, informative JSON error the client can act on.
        raise HTTPException(
            status_code=500,
            detail=f"Failed to process document: {str(e)}",
        )


class AskRequest(BaseModel):
    question: str


@app.post("/qa/ask", tags=["Medical Q&A"])
def ask_medical_question(payload: AskRequest):
    """
    Answers a question using RAG over whatever medical documents have been
    uploaded via /qa/upload. Returns "not enough information" rather than
    guessing if nothing relevant has been uploaded yet.
    """
    if _vectorstore is None:
        raise HTTPException(
            status_code=400,
            detail="No medical documents have been uploaded yet. Call /qa/upload first.",
        )

    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Question must not be empty.")

    try:
        retriever = _vectorstore.as_retriever(search_kwargs={"k": 4})
        docs = retriever.invoke(payload.question)
        context = "\n\n".join(d.page_content for d in docs)

        prompt = ChatPromptTemplate.from_template(
            """You are a medical information assistant. Use ONLY the context below
to answer the question. This is for informational purposes only and is not
a substitute for professional medical advice. If the answer is not in the
context, say so clearly - do not guess.

Context:
{context}

Question:
{question}

Answer:"""
        )
        llm = get_llm()
        chain = prompt | llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": payload.question})

        return {
            "question": payload.question,
            "answer": answer,
            "sources": [
                {
                    "source": d.metadata.get("source", "unknown"),
                    "page": d.metadata.get("page", "?"),
                }
                for d in docs
            ],
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate answer: {str(e)}")


# ---------------------------------------------------------------------------
# GLOBAL EXCEPTION HANDLER (catches anything not already handled above)
# ---------------------------------------------------------------------------
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"detail": f"Unexpected server error: {str(exc)}"},
    )