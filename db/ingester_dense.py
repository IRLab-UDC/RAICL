import os

import pandas as pd
from huggingface_hub import login
from dotenv import load_dotenv
from transformers import AutoModel
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import torch
from cleantext import clean

load_dotenv(dotenv_path=".env")

hf_token = os.getenv("HUGGINGFACE_TOKEN")
dataset_path = os.getenv("DATASET_PATH")
embedding_model_id = os.getenv("EMBEDDING_MODEL_ID")
qdrant_url = os.getenv("QDRANT_URL")

if not all([hf_token, dataset_path, embedding_model_id, qdrant_url]):
    raise ValueError("One or more required environment variables are missing.")

def clean_text(text: str) -> str:
    return clean(text,
                 fix_unicode=True,               # fix various unicode errors
                 to_ascii=True,                  # transliterate to closest ASCII representation
                 lower=False,                     # lowercase text
                 # fully strip line breaks as opposed to only normalizing them
                 no_line_breaks=True,
                 no_urls=True,                  # replace all URLs with a special token
                 no_emails=True,                # replace all email addresses with a special token
                 no_phone_numbers=True,         # replace all phone numbers with a special token
                 no_numbers=False,               # replace all numbers with a special token
                 no_digits=False,                # replace all digits with a special token
                 no_currency_symbols=False,      # replace all currency symbols with a special token
                 no_punct=False,                 # remove punctuations
                 replace_with_punct="",          # instead of removing punctuations you may replace them
                 replace_with_url="<URL>",
                 replace_with_email="<EMAIL>",
                 replace_with_phone_number="<PHONE>",
                 replace_with_number="<NUMBER>",
                 replace_with_digit="0",
                 replace_with_currency_symbol="<CUR>",
                 lang="en"                       # set to 'de' for German special handling
                 )


def recreate_qdrant_collection(client: QdrantClient, collection_name: str, size: int = 1024) -> None:
    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)
    client.create_collection(collection_name, vectors_config=VectorParams(size=size, distance=Distance.COSINE))


def process_dataset(client: QdrantClient, collection_name: str, dataset_path: str, embedding_model_id: str) -> None:
    dataframe = pd.read_csv(dataset_path, sep="\t")
    df_eval = pd.read_csv('data/eval.tsv', sep="\t") 
    dataframe = dataframe[~dataframe["id"].isin(df_eval["id"])].reset_index(drop=True) # make sure eval data is not in the training set

    model = AutoModel.from_pretrained(embedding_model_id, trust_remote_code=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    
    batch_size = 1024
    total_rows = len(dataframe)
    
    for start_idx in tqdm(range(0, total_rows, batch_size), desc="Creating and upserting embeddings"):
        end_idx = min(start_idx + batch_size, total_rows)
        batch = dataframe.iloc[start_idx:end_idx]

        texts = batch['text'].tolist()
        texts = [clean_text(text) for text in texts]
        labels = batch['label'].tolist()
        indices = batch.index.tolist()

        embeddings = model.encode(texts, task="text-matching")

        points = [
            PointStruct(
                id=idx,
                vector=embedding,
                payload={
                    'label': label,
                    'text': text
                }
            )
            for idx, embedding, label, text in zip(indices, embeddings, labels, texts)
        ]

        client.upsert(
            collection_name=collection_name,
            wait=True,
            points=points,
        )


def main():
    client = QdrantClient(url=qdrant_url, timeout=360,)
    collection_name = "jinaai-metahate"
    recreate_qdrant_collection(client, collection_name, size=1024)
    process_dataset(client, collection_name, dataset_path, embedding_model_id)


if __name__ == "__main__":
    main()
