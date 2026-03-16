# Smart Doc Assistant V2 (simplificado)

MVP de RAG com FastAPI, Gemini e FAISS para perguntas sobre PDFs.

## Descrição

Pretendi simplificar o projeto e tomar melhores decisões para poder fazer uma aplicação mais escalável futuramente.

## Requisitos
- Python 3.10+

## Setup rapido
1) Crie um ambiente virtual e ative
```bash
python -m venv venv
source venv/bin/activate
```

2) Instale dependencias
```bash
pip install -r requirements.txt
```

3) Configure as variaveis
```bash
cp .env.example .env
```
Edite o .env e preencha a chave.

## Rodar
```bash
uvicorn main:app --reload
```
Abra:
- http://127.0.0.1:8000/docs

## Uso
1) POST /upload com arquivo PDF
2) POST /ask com JSON:
```json
{
  "question": "Sua pergunta aqui"
}
```

## Variaveis de ambiente
- GEMINI_API_KEY
- EMBEDDING_MODEL (default: models/gemini-embedding-001)
- LLM_MODEL (default: models/gemini-flash-latest)
