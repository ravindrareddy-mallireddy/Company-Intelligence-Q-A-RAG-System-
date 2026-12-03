# Company Intelligence Q&A: RAG System

A retrieval-augmented generation (RAG) pipeline for asking plain-English questions about 13,177 UK companies extracted from the Companies House API by the [Company Intelligence Extractor](https://github.com/ravindrareddy-mallireddy/Company-Intelligence-Extractor). It indexes each company's pre-computed sentence-transformer embedding in ChromaDB, retrieves the most similar companies for a question and asks an LLM (Llama 3.1 8B through the Groq API) to answer from those results only. It solves a simple problem: finding companies by what they do (for example 'cybersecurity companies in London') instead of by exact name or SIC code.

---

## Key features

- **Vector index:** loads 13,177 companies and their 384-dimension embeddings into an in-memory ChromaDB collection (cosine distance, added in batches of 1,000).
- **Metadata per company:** name, SIC code, cluster label, town and website, returned with every result.
- **Semantic retrieval:** embeds the question with `all-MiniLM-L6-v2` and returns the top 5 companies with cosine similarity scores.
- **Grounded answer generation:** the Groq API with `llama-3.1-8b-instant` (temperature 0.3, up to 400 tokens) answers using only the retrieved companies.
- **Latency and similarity reporting:** each query reports end-to-end latency and similarity scores.
- **Evaluation:** summary statistics and charts for a set of test queries, saved as `rag_evaluation.png`.
- **Cluster distribution:** chart of which company clusters are retrieved most often.
- **Interactive Q&A loop** in the notebook.
- **Error handling and input checks:** empty queries are rejected, and API or retrieval errors are returned as error results instead of crashing.

---

## Architecture

```
User query
    |
Embed query (sentence-transformers: all-MiniLM-L6-v2, 384 dimensions)
    |
Retrieve top 5 companies (ChromaDB, cosine distance)
    |
Generate answer (Groq API: Llama 3.1 8B Instant)
    |
Answer + retrieved companies + similarity scores + latency
```

The company embeddings were computed in the Extractor project from each company's scraped website text using the same model. Queries are embedded at run time.

---

## Tech stack

| Component | Tool |
|-----------|------|
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector database | ChromaDB (in-memory client) |
| LLM | Groq API, `llama-3.1-8b-instant` (Llama 3.1 8B) |
| Data | pandas, NumPy |
| Charts | Matplotlib |
| Secrets | python-dotenv |
| Data source | Companies House API (via the Company Intelligence Extractor) |

---

## Results and metrics

Measured in the notebook on 5 test queries ('Find software companies based in London', 'Which companies work in cybersecurity?', 'Show me fintech or financial services companies', 'Find AI or machine learning companies', 'Which companies are in Manchester?'):

| Metric | Value |
|--------|-------|
| Companies indexed | 13,177 |
| Average end-to-end latency (retrieval + LLM) | 0.31 s |
| Latency range | 0.26 s to 0.49 s |
| Average top-1 cosine similarity | 0.609 |
| Average mean similarity (top 5) | 0.579 |
| Queries with top-1 similarity above 0.5 | 5 of 5 |

![RAG evaluation](rag_evaluation.png)

Caveats:
- This is a 5-query check, not a benchmark. Similarity scores show how close the matches are, not whether the answers are correct. There is no labelled relevance set, so precision, recall and MRR are not measured.
- Latency depends on the Groq API and the network at the time of the run.

---

## Project structure

```
Company-Intelligence-Q-A-RAG-System-/
├── company_intelligence_rag.ipynb   main RAG pipeline
├── companies_final.csv              13,177 companies with website, cluster and cluster label
├── embeddings.npy                   pre-computed embeddings (13,177 x 384)
├── rag_evaluation.png               evaluation charts
└── README.md
```

A `.env` file holding your API key is also needed (not committed to git).

---

## Setup and how to run

1. Install dependencies:
```bash
pip install chromadb groq sentence-transformers python-dotenv matplotlib pandas numpy
```

2. Create a `.env` file:
```
GROQ_API_KEY=your_groq_api_key_here
```
Get a free API key at [console.groq.com](https://console.groq.com). Never commit this file.

3. Make sure `companies_final.csv` and `embeddings.npy` are in the project folder.

4. Run the notebook:
```bash
jupyter notebook company_intelligence_rag.ipynb
```

## Example queries

- "Find software companies based in London"
- "Which companies work in cybersecurity?"
- "Show me fintech or financial services companies"
- "Find AI or machine learning companies in Manchester"

---

## Tests and CI

There are no automated tests and no CI. The project is a single notebook.

## Deployment

Not deployed. It runs locally in Jupyter.

---

## Limitations and next steps

- The ChromaDB client is in-memory, so the index is rebuilt on every run. A persistent client would avoid this.
- Locations are only in the metadata and the document text. Questions like 'in Manchester' rely on semantic similarity, not a metadata filter. Adding `where` filters on location and SIC code would make these queries exact.
- Company embeddings come from website text, but the stored documents contain only name, SIC code, cluster and location. The LLM therefore sees little about what each company does.
- Evaluation is only 5 queries with no relevance labels. Next step: a labelled query set to measure precision at k and MRR, plus reranking.
- Next steps: wrap it in a small API or Streamlit app and add tests.

## Related projects

- [Company Intelligence Extractor](https://github.com/ravindrareddy-mallireddy/Company-Intelligence-Extractor): extracted and clustered the underlying company data using the Companies House API, HDBSCAN and UMAP.
- [Customer Feedback Intelligence Platform](https://github.com/ravindrareddy-mallireddy/customer-feedback-intelligence)
