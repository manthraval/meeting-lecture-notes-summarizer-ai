# AI Meeting / Lecture Notes Summarizer

Generates a summary, key points and action items from meeting or lecture transcripts.
Engines: **IBM watsonx.ai (Granite)** and an **offline TF-IDF NLP engine**.

## Files
| File | Purpose |
|---|---|
| app.py | Complete Streamlit application |
| meetings_dataset.csv | Dataset (transcripts + reference summaries) |
| requirements.txt | Python libraries |
| Project_Report.pdf | Overview + UI/output screenshots (add yours) |

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## IBM watsonx.ai setup (optional)
1. Create an IBM Cloud account, then a watsonx.ai project.
2. Copy the API key and Project ID into the sidebar (or set env vars
   `WATSONX_APIKEY`, `WATSONX_PROJECT_ID`, `WATSONX_URL`).
