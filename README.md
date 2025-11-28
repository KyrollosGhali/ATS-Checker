# CV_LLM_Detector

**Overview**

This repository contains a small proof-of-concept application and notebook for extracting and analyzing information from CVs/resumes using LLMs and tokenization tools. The notebook `CV_LLM_Detector.ipynb` demonstrates PDF text extraction, building LangChain prompt chains, and counting tokens with `tiktoken`.

**Contents**
- `CV_LLM_Detector.ipynb`: Notebook with examples for PDF extraction, prompt chains, dataset loading, and token counting.
- `app.py`: (If present) small runner script for parts of the project.
- `CV_LLM_Detector.csv`: dataset or exported CSV (if present).

**Requirements**
- Python 3.8+ recommended.
- Key Python packages used in the notebook:
  - `tiktoken` (tokenization)
  - `langchain` / `langchain_core` (prompt chains)
  - `langchain_groq` (Groq integration) — optional
  - `datasets` (Hugging Face datasets)
  - `pypdf` (PDF extraction)

Install (recommended inside a virtualenv):

```cmd
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install tiktoken langchain datasets pypdf
# If you use Groq integration:
pip install langchain_groq
```

**Quick Start**

Open the notebook `CV_LLM_Detector.ipynb` (e.g., in VS Code or Jupyter) and run cells in order. The notebook demonstrates:

- Extracting text from a PDF with `pypdf`.
- Building LangChain prompt templates and chains using `ChatGroq` (where applicable).
- Loading a sample dataset with `datasets` and converting to pandas.
- Counting tokens using `tiktoken` (with a safe encoding lookup + fallback).

If you prefer to run `app.py`, inspect the file and run:

```cmd
python app.py
```

**Tokenization / Encoding Notes**

- If you see an error like `ValueError: Unknown encoding gpt-oss-120b` it means `tiktoken` does not recognize the model name as a built-in mapping.
- The notebook includes a robust pattern to determine encoding and fall back to a known encoding:

  - Try: `tiktoken.encoding_for_model(model_name)`
  - If that raises an error, call `tiktoken.list_encoding_names()` to inspect available encodings and fall back to `tiktoken.get_encoding("cl100k_base")` which is compatible with many OpenAI-style models.

Example snippet (already added to the notebook):

```python
import tiktoken
model_name = "gpt-oss-120b"
try:
    tokenizer = tiktoken.encoding_for_model(model_name)
except Exception as e:
    print("encoding_for_model failed:", e)
    print("Available encodings:", tiktoken.list_encoding_names())
    tokenizer = tiktoken.get_encoding("cl100k_base")
    print("Falling back to 'cl100k_base'.")
tokens = tokenizer.encode(text)
print("Token count:", len(tokens))
```

**Common Issues & Troubleshooting**

- KeyError: `'job_criteria'` — this means a dictionary or dataframe access expects a column/key named `job_criteria` but it is missing. Replace with the correct column name (for example `job_description_text` from the dataset) or add a column before invoking the chain.

  Example fix when invoking an HR chain:

  ```python
  HR_response = chain_HR.invoke({
      "education": eductional_response,
      "experience": experience_response,
      "job_criteria": train.loc[0, "job_description_text"],
      "projects": projects_response
  })
  ```

- If you require exact tokenizer parity with an OSS model, consult that model's repository or tokenizer files (Hugging Face `AutoTokenizer` or a tokenizer.json) and use the official tokenizer for token counts rather than guessing an encoding.

**Next Steps / Tips**

- If you want me to run the notebook token-count cell and show output, I can execute it locally (if you allow running). Otherwise, run the notebook cell that contains the `tiktoken` snippet to verify the token count.
- If you want exact tokenization parity with `openai/gpt-oss-120b`, provide the model repo or tokenizer info and I will adapt the notebook to use that tokenizer (Hugging Face tokenizers are commonly used).

**License & Contact**

Use this code as a starting point. If you want, I can add a `requirements.txt`, example `app.py` runner, or tests.
