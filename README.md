# Evidence-Grounded Answer Evaluation

## Motivation

Learners and teachers should be able to practice with quiz questions and find answers grounded in the material they are studying.

## Current scope

The verifier indexes PDFs in PostgreSQL and preserves formulas alongside text, with PDF page and section references. The CLI provides two modes:

- **Quiz** generates one question from the selected PDFs.
- **AnswerFinder** answers individual questions or supports a chat with follow-up questions. Both use evidence from active, ready PDF versions in PostgreSQL.

## Path ahead

The chatbot will be extended to support Quiz mode alongside AnswerFinder. Quiz mode will reuse the existing retrieval and question-generation logic.

## Index and publish a PDF

Place a PDF you want to index in the local `source_truth/` directory. Ingestion stages a build and writes a Markdown reconstruction under `outputs/reconstructed/` for review.

```bash
.venv/bin/python -m oqm_verifier ingest Evaluation_of_RAG.pdf
```

Review the reconstruction, then enter the document version ID printed by ingestion to mark that version active and ready.

```bash
read -r -p "Approved document version ID: " version_id
.venv/bin/python -m oqm_verifier publish "$version_id"
```

## AnswerFinder

AnswerFinder's answer and chat commands use the LangChain OpenAI adapter.

```bash
.venv/bin/python -m pip install "langchain-core==1.8.5" "langchain-openai==1.8.5"
```

Give the command a question. It searches every active `READY` version in PostgreSQL and prints a source-grounded answer or an insufficient-evidence message. Add `--cost` to display the estimated API cost.

```bash
.venv/bin/python -m oqm_verifier answer "What does faithfulness measure in RAG evaluation?" --cost
```

### Chat

Start a conversation from the repository directory.

```bash
.venv/bin/python -m oqm_verifier chat
```

Each session allows up to 10 completed turns. AnswerFinder uses the two most recent completed turns to interpret follow-up questions and can ask for clarification once per question. Enter `/skip` at the clarification prompt to return to the main prompt without using a turn. Enter `/exit` to end the session.

## Quiz

Give the command a topic and list the PDFs after a single `--pdf` option. The prototype asks one question based on the selected PDFs.

```bash
.venv/bin/python -m oqm_verifier quiz "RAG evaluation" --pdf Evaluation_of_RAG.pdf Self_RAG.pdf
```
