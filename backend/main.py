from pathlib import Path
from io import BytesIO
from uuid import uuid4
from typing import Literal
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pypdf import PdfReader
from .research import research
import json

ROOT=Path(__file__).resolve().parents[1]
app=FastAPI(title="ScholarGraph",version="1.0.0")
class Page(BaseModel):
    page:int=Field(ge=1,le=300)
    text:str=Field(min_length=1,max_length=100_000)
class Paper(BaseModel):
    id:str=Field(min_length=1,max_length=100)
    title:str=Field(min_length=1,max_length=300)
    author:str=""
    year:str=""
    demo:bool=False
    pages:list[Page]=Field(min_length=1,max_length=150)
class Query(BaseModel):
    question:str=Field(min_length=3,max_length=1500)
    papers:list[Paper]=Field(min_length=1,max_length=20)
    mode:Literal["answer","compare","gaps"]="answer"
    engine:Literal["extractive","ollama"]="extractive"

@app.get("/api/health")
def health():
    return {"status":"ok","workflow":"LangGraph","local":True}
@app.get("/api/demo")
def demo():
    return json.loads((ROOT/"web/demo.json").read_text(encoding="utf-8"))
@app.post("/api/upload")
async def upload(file:UploadFile=File(...)):
    raw=await file.read(10*1024*1024+1)
    if len(raw)>10*1024*1024: raise HTTPException(413,"File exceeds 10 MB.")
    name=Path(file.filename or "Untitled").name
    suffix=Path(name).suffix.lower()
    try:
        if suffix==".pdf":
            pdf=PdfReader(BytesIO(raw))
            if pdf.is_encrypted: raise ValueError("Encrypted PDFs are unsupported.")
            if len(pdf.pages)>150: raise ValueError("Maximum 150 pages.")
            pages=[{"page":i+1,"text":(p.extract_text() or "").strip()[:100000]} for i,p in enumerate(pdf.pages)]
        elif suffix in (".txt",".md"):
            pages=[{"page":1,"text":raw.decode("utf-8").strip()[:100000]}]
        else:
            raise ValueError("Choose a PDF, TXT or Markdown file.")
        pages=[p for p in pages if p["text"]]
        if not pages: raise ValueError("No readable text found. Scanned PDFs need OCR first.")
        if sum(len(p["text"]) for p in pages)>500000: raise ValueError("Document exceeds 500,000 extracted characters.")
        return {"id":str(uuid4()),"title":Path(name).stem[:300],"author":"Uploaded document","year":"","demo":False,"pages":pages}
    except ValueError as e: raise HTTPException(422,str(e))
    except Exception: raise HTTPException(422,"Could not read this document.")
    finally: await file.close()

@app.post("/api/research")
def run(q:Query):
    if sum(len(p.text) for d in q.papers for p in d.pages)>800000: raise HTTPException(413,"Selected documents exceed total text limit.")
    if len({p.id for p in q.papers})!=len(q.papers): raise HTTPException(422,"Duplicate paper IDs.")
    return research(q.question,[p.model_dump() for p in q.papers],q.mode,q.engine)
app.mount("/",StaticFiles(directory=ROOT/"web",html=True),name="frontend")
