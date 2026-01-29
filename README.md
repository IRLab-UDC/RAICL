# 🚀 Inference-Time In-Context Learning for Hate Speech Detection via Semantic Retrieval

This repository contains the code and data for **RAICL**, a retrieval-augmented in-context learning framework for robust hate speech detection in social media content. **RAICL** combines dynamically retrieved demonstrations with large language model (LLM) prompting, allowing models to adapt to evolving content without retraining.


## 📑 Citation 

Soon! 🚀


## 🗂️ Project Structure

```bash
.
├── data/
│ ├── eval.tsv # Evaluation dataset
│ ├── metahate.tsv # Main dataset for demonstration retrieval
│ └── prompts.md # Prompt templates and instructions
├── db/
│ ├── ingester_dense.py # Script to index dense embeddings into Qdrant
│ └── ingester_hybrid.py # Script to index hybrid (dense + BM25) embeddings
├── raicl-batched-inference.py # Main inference script for RAICL
└── README.md
```


## ⚙️ Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
````

2. Create a .env file with the following variables:

```bash
HUGGINGFACE_TOKEN=<your_hf_token>
EMBEDDING_MODEL_ID=<embedding_model_name>
QDRANT_URL=<qdrant_instance_url>
DATASET_PATH=<path_to_metahate_tsv>
```

3. Make sure you have a GPU available for inference with large models.


## 🗄️ Database setup

To use **RAICL**, you need to have a running `Qdrant` instance. You can easily start one using **Docker** 🐳:

```bash
docker pull qdrant/qdrant
docker run -d -p 6333:6333 -p 6334:6334 \
    -v "data/qdrant_storage:/qdrant/storage:z" \
    qdrant/qdrant
```

This command will:

- 🧱 Pull the latest `Qdrant` image

- 🚀 Run it in the background on ports 6333 (REST) and 6334 (gRPC)

- 💾 Mount your local directory data/qdrant_storage to persist stored vectors

Once `Qdrant` is running, you can proceed with dataset ingestion as described below.

### 💠 Dense ingestion

Index dataset into `Qdrant` using dense embeddings:

```bash
python db/ingester_dense.py
````


### ⚖️ Hybrid ingestion

Index dataset into `Qdrant` using hybrid sparse + dense retrieval:

```bash
python db/ingester_hybrid.py
````

- 🧠 Dense embeddings are computed using a pretrained AutoModel.from_pretrained.

- 🧩 Sparse embeddings (BM25) improve coverage for rare or domain-specific terms.

- 📦 Both scripts create `Qdrant` collections and upsert the vectors with payloads (text and label).

## 🤖 Inference

Run retrieval-augmented in-context learning with your selected LLM:

```bash
python raicl-batched-inference.py \
    --dataset data/eval.tsv \
    --model <model-name> \
    --icl_examples k \
    --inverse \
    --mix \
    --by_label \
    --bm25
```

### ⚙️ Arguments

- `--dataset`: Path to the dataset (CSV or TSV) for inference.

- `--model`: Choose among gemma3-4B, gemma3-12B, llama3.1-8B, nemo.

- `--output`: Output predictions file (default: predictions.tsv).

- `--icl_examples`: Number of examples to retrieve for in-context learning.

- `--by_label`: Retrieve examples per label to balance demonstrations.

- `--zero_shot`: Skip in-context examples and perform zero-shot evaluation.

- `--bm25`: Use hybrid retrieval (BM25 + dense).

- `--random`: Randomly select examples for in-context learning.

- `--degrade`: Number of shots to randomly flip labels for robustness analysis.

- `--inverse`: Reverse order of retrieved examples.

- `--mix`: Interleave examples from different labels.


## 🔍 Retrieval Methods

- 💠 *Dense Retrieval*: Retrieve top-$k$ semantically similar examples using embeddings.

- ⚖️ *Hybrid Retrieval*: Retrieve a candidate pool via BM25 (lexical match), then rerank with dense embeddings.

- 🎲 *Random Retrieval*: Pick random examples from the indexed dataset for ablation or baseline.


## 📤 Output

Predictions are saved as CSV with the following structure:

```bash
id,text,icl,<model>_prediction
```

Where:

- `icl` contains the examples retrieved for that query.

- `<model>_prediction` is the model's prediction (`True` or `False`).


## 📝 Notes

- 🧠 No model fine-tuning is required; **RAICL** uses in-context learning.

- ⚠️ The quality of retrieved examples is important: mislabeled or irrelevant demonstrations can reduce performance.


## ⚠️ Disclaimer 

This repository includes content that may contain hate speech, offensive language, or other forms of inappropriate and objectionable material. The content present in the dataset or code is not created or endorsed by the authors or contributors of this project. It is collected from various sources and does not necessarily reflect the views or opinions of the project maintainers.  The purpose of using this repository is for research, analysis, or educational purposes only. The authors do not endorse or promote any harmful, discriminatory, or offensive behavior conveyed in the dataset.

Users are advised to exercise caution and sensitivity when interacting with or interpreting the repository. If you choose to use the datasets or models, it is recommended to handle the content responsibly and in compliance with ethical guidelines and applicable laws.  The project maintainers disclaim any responsibility for the content within the repository and cannot be held liable for how it is used or interpreted by others.


## 🙏 Acknowledgements 

Soon! 🚀


## 📜 License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

The Apache License 2.0 is an open-source license that allows you to use the software for any purpose, to distribute it, to modify it, and to distribute modified versions of the software under the terms of the license.

For more details, please refer to the [Apache License 2.0](http://www.apache.org/licenses/LICENSE-2.0).

## 📬 Contact 

Soon! 🚀
