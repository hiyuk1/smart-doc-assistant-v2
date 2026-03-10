import os
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

# import LangChain
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_google_genai._common import GoogleGenerativeAIError
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

app = FastAPI(title="Smart Doc Assistant V2", description="Rag leve usando Gemini e FAISS")

# vector
vector_store = None

class QuestionRequest(BaseModel):
    question: str

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    global vector_store
    
    if not file.filename or not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Sem PDF")

    # 1. Salva o PDF temporariamente
    temp_path = f"temp_{file.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        # 2. Lê o PDF
        loader = PyPDFLoader(temp_path)
        try:
            docs = loader.load()
        except Exception as exc:
            raise HTTPException(
                status_code=400,
                detail="Arquivo PDF invalido ou corrompido. Verifique o arquivo e tente novamente.",
            ) from exc

        # 3. Quebra o texto de forma inteligente (Semantic Chunking básico)
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, 
            chunk_overlap=200
        )
        splits = text_splitter.split_documents(docs)

        # 4. Cria os Embeddings e salva no FAISS (Banco Vetorial)
        embedding_model = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-001")
        embeddings = GoogleGenerativeAIEmbeddings(model=embedding_model)
        try:
            vector_store = FAISS.from_documents(splits, embeddings)
        except GoogleGenerativeAIError as exc:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Erro ao gerar embeddings. Verifique o modelo em EMBEDDING_MODEL "
                    "e se sua chave tem acesso ao modelo."
                ),
            ) from exc

        return {"message": f"PDF '{file.filename}' processado com sucesso! Foram gerados {len(splits)} pedaços de texto. Já pode mandar as perguntas."}
    
    finally:
        # Limpa o arquivo temporário pra não sujar o PC
        if os.path.exists(temp_path):
            os.remove(temp_path)

@app.post("/ask")
async def ask_question(request: QuestionRequest):
    global vector_store
    
    if vector_store is None:
        raise HTTPException(status_code=400, detail="Nenhum PDF foi carregado ainda. Faça o upload primeiro!")

    # 1. Configura o cérebro (LLM do Google)
    llm_model = os.getenv("LLM_MODEL", "models/gemini-flash-latest")
    llm = ChatGoogleGenerativeAI(model=llm_model, temperature=0.3)

    # 2. Cria o prompt (as regras do jogo pro LLM)
    system_prompt = (
        "Você é um assistente especialista em analisar documentos. "
        "Use APENAS os pedaços de contexto recuperados abaixo para responder à pergunta. "
        "Se você não souber a resposta baseada no contexto, diga que não sabe, não invente nada.\n\n"
        "{context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # 3. Monta a corrente (Chain) que busca no FAISS e joga pro LLM
    retriever = vector_store.as_retriever(search_kwargs={"k": 3}) # Pega os 3 trechos mais relevantes
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    # 4. Executa a pergunta
    try:
        response = rag_chain.invoke({"input": request.question})
    except ChatGoogleGenerativeAIError as exc:
        raise HTTPException(
            status_code=400,
            detail=(
                "Erro ao chamar o modelo. Verifique LLM_MODEL e se sua chave "
                "tem acesso ao modelo."
            ),
        ) from exc

    return {"answer": response["answer"]}