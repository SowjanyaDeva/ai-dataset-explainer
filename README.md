# 🔍 AI Dataset Explainer

An AI-powered tool that takes any CSV file and produces a full plain-English report — what the data means, data quality issues, column insights, and suggested questions to investigate.

Built entirely with **free, open-source tools**. No API keys. No subscriptions. Runs locally on your machine.

---

## What it does

- **Profiles every column** — data types, null counts, distributions, outliers, top values
- **AI overview** — the AI explains what the dataset is likely about and what to watch out for
- **Per-column AI insights** — plain English explanation of what each column means and its data quality
- **Suggested questions** — 5 analytical questions you could investigate with this data
- **Downloadable report** — export everything as a Markdown file

## Tech stack

| Tool | Purpose | Cost |
|------|---------|------|
| [Ollama](https://ollama.com) | Run AI models locally | Free |
| [Llama 3.2](https://ollama.com/library/llama3.2) | The AI model | Free / open source |
| [Streamlit](https://streamlit.io) | Web UI | Free |
| [Pandas](https://pandas.pydata.org) | Data profiling | Free |
| Python | Everything else | Free |

---

## Quick start

### 1. Install Ollama
Download from [ollama.com](https://ollama.com/download) and install it.

### 2. Pull the AI model
```bash
ollama pull llama3.2
```

### 3. Start Ollama
```bash
ollama serve
```

### 4. Clone this repo and install dependencies
```bash
git clone https://github.com/YOUR_USERNAME/ai-dataset-explainer
cd ai-dataset-explainer
pip install -r requirements.txt
```

### 5. Run the app
```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501` and upload any CSV file.

---

## Example output

Upload a sales CSV and you'll get:

> *"This dataset appears to contain transactional sales records with customer, product, and revenue information across multiple regions. The date column spans 3 years of data from 2021-2023. Key data quality concerns include 12% missing values in the 'region' column and 47 outliers in 'order_value' that may represent bulk orders or data entry errors..."*

---

## Project structure

```
ai-dataset-explainer/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
└── README.md           # This file
```

---

## Author

Built as a portfolio project to demonstrate AI integration in data engineering workflows.
