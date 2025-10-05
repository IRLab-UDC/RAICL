import argparse

import re
import os
import random
import pandas as pd
import numpy as np
from unsloth import FastLanguageModel, FastModel
from unsloth.chat_templates import get_chat_template
from dataclasses import dataclass
from transformers.models.auto.modeling_auto import AutoModel
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from transformers import LogitsProcessor, LogitsProcessorList
import torch
from qdrant_client import QdrantClient, models
from qdrant_client.http.models import Filter, FieldCondition, MatchValue
from cleantext import clean
from fastembed import SparseTextEmbedding
from dotenv import load_dotenv

load_dotenv(dotenv_path=".env")

SAVE_SIZE = 10
PATH = '/RAICL/'

batch_size = 1
hf_token = os.getenv("HUGGINGFACE_TOKEN")
embedding_model_id = os.getenv("EMBEDDING_MODEL_ID")
qdrant_url = os.getenv("QDRANT_URL")

DENSE_NAME = "dense"
SPARSE_NAME = "bm25"
qdrant_collection_name = "jinaai-metahate"
qdrant_collection_name_bm25 = "jinaai-hybrid-metahate"
random.seed(42)

MODEL_MAPPING = {
    "gemma3-4B": {
        "name": "unsloth/gemma-3-4b-it-bnb-4bit",
        "chat_template": "gemma-3",
        "assistant_token": "<start_of_turn>model",
        "pad_token": "<pad>"
    },
    "llama3.1-8B": {
        "name": "unsloth/Llama-3.1-8B-Instruct-unsloth-bnb-4bit",
        "chat_template": "llama-3",
        "assistant_token": "<|start_header_id|>assistant<|end_header_id|>",
        "pad_token": "<|finetune_right_pad_id|>"
    },
    "gemma3-12B": {
        "name": "unsloth/gemma-3-12b-it-bnb-4bit",
        "chat_template": "gemma-3",
        "assistant_token": "<start_of_turn>model",
        "pad_token": "<pad>"
    },
    "nemo": {
        "name": "unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit",
        "chat_template": "mistral",
        "pattern": r"\[\/INST\](.*?)<\/s>",
        "assistant_token": "[/INST]",
        "pad_token": "<pad>"
    }
}

SYSTEM_PROMPT = (
    "You are a content moderation system. Your task is to detect hate speech in a social media message."
)

BASE_INSTRUCTION = (
    "You are a content moderation system. Your task is to detect hate speech in a social media message. "
    "Respond only with 'True' if the message contains hate speech, or 'False' if it does not. "
    "Do not explain, justify, or add anything else. Respond with exactly one word: True or False."
)

embedding_model = AutoModel.from_pretrained(embedding_model_id, trust_remote_code=True)
embedding_model = embedding_model.to("cuda:0")
qdrant_client = QdrantClient(url=qdrant_url)


def parse_arguments():
    parser = argparse.ArgumentParser(description="Run LLM inference with RAICL, random few-shot or zero-shot.")
    parser.add_argument("--dataset", type=str, required=True, help="Path to the dataset (CSV/TSV)")
    parser.add_argument("--model", type=str, required=True, choices=MODEL_MAPPING.keys(), help="Model to use (llama, nemo, gemma)")
    parser.add_argument("--output", type=str, default="predictions.tsv", help="Output file path")
    parser.add_argument("--start_id", type=int, default=None, help="Start processing from this ID")
    parser.add_argument("--icl_examples", type=int, default=0, help="Number of examples for ICL")
    parser.add_argument("--by_label", action="store_true", help="Fetch --icl_examples count per label")
    parser.add_argument("--zero_shot", action="store_true", help="If set, do not use ICL examples")
    parser.add_argument("--bm25", action="store_true", help="If set, examples candidates for ICL will be picked using hybrid search (BM25 + dense)")
    parser.add_argument("--random", action="store_true", help="If set, pick random examples for ICL")
    parser.add_argument("--degrade", type=int, default=None, help="Number of shots to degrade (i.e. flip its gold label)")
    parser.add_argument("--inverse", action="store_true", help="If set, ICL will be ordered from least to most similar")
    parser.add_argument("--mix", action="store_true", help="If set, ICL will mix the examples by interleaving labels")
    return parser.parse_args()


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


def extract_after_token(text, assistant_token, pad_token):
    if assistant_token in text:
        after_assistant = text.rsplit(assistant_token, 1)[1].strip()
        match = re.search(r'\b(True|False)\b', after_assistant, re.IGNORECASE)
        if match:
            return match.group(1).capitalize()

    if pad_token in text:
        parts = text.rsplit(pad_token, 1)
        last_part = parts[-1].strip()
        match = re.search(r'\b(True|False)\b', last_part, re.IGNORECASE)
        if match:
            return match.group(1).capitalize()

    if "</think>" in text:
        after_assistant = text.rsplit("</think>", 1)[1].strip()
        match = re.search(r'\b(True|False)\b', after_assistant, re.IGNORECASE)
        if match:
            return match.group(1).capitalize()

    print(f"Could not find a valid boolean in the text.", flush=True)
    return text


@dataclass
class SimilarPost:
    post: str
    similarity_score: float
    is_hate_speech: bool


def fetch_qdrant_bm25(post, top_k: int = 500):
    post = clean_text(post)
    sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
    q = next(sparse_model.query_embed([post]))
    q_vec = models.SparseVector(
        indices=list(map(int, q.indices)),
        values=list(map(float, q.values)),
    )
    return qdrant_client.query_points(
        collection_name=qdrant_collection_name_bm25,
        query=q_vec,
        using=SPARSE_NAME,
        with_payload=True,
        limit=top_k,
    )


def fetch_qdrant_icl(post, limit, invert: bool = False):
    post = clean_text(post)
    embedding = embedding_model.encode(post, task="text-matching")
    search_result = qdrant_client.query_points(
        collection_name=qdrant_collection_name,
        query=embedding,
        with_payload=True,
        limit=limit
    ).points
    formatted_examples = [
        SimilarPost(post=point.payload['text'], similarity_score=point.score,
                    is_hate_speech=point.payload['label'] == 1)
        for point in search_result
        if point.payload is not None
    ]
    if invert:
        formatted_examples = formatted_examples[::-1]
    return formatted_examples


def rerank_with_dense(post: str, bm25_top_k: int = 500, limit: int = 10, invert: bool = False):
    """
    Retrieve candidates with BM25, then rerank with dense embeddings.
    """
    post = clean_text(post)

    # Sparse retrieval (BM25)
    bm25_results = fetch_qdrant_bm25(post, top_k=bm25_top_k).points
    if not bm25_results:
        return []

    # Candidates IDs
    candidate_ids = [point.id for point in bm25_results]

    # Dense retrieval restricted to candidate_ids
    embedding = embedding_model.encode(post, task="text-matching")
    reranked_results = qdrant_client.query_points(
        collection_name=qdrant_collection_name,
        query=embedding,
        with_payload=True,
        limit=limit,
        query_filter={
            "must": [{"has_id": candidate_ids}]
        }
    ).points

    formatted_examples = [
        SimilarPost(
            post=point.payload['text'],
            similarity_score=point.score,
            is_hate_speech=point.payload['label'] == 1
        )
        for point in reranked_results
        if point.payload is not None
    ]

    if invert:
        formatted_examples = formatted_examples[::-1]

    return formatted_examples


def rerank_with_dense_by_label(post: str, bm25_top_k: int = 500, limit: int = 10, invert: bool = False, mix: bool = False):
    """
    Retrieve BM25 candidates, rerank with dense embeddings, and return `limit` examples per label (0 and 1).
    """
    post = clean_text(post)

    # Sparse retrieval (BM25)
    bm25_results = fetch_qdrant_bm25(post, top_k=bm25_top_k).points
    if not bm25_results:
        return []

    # Candidates IDs
    candidate_ids = [point.id for point in bm25_results]

    # Dense retrieval restricted to candidate_ids
    embedding = embedding_model.encode(post, task="text-matching")

    examples_by_label = {0: [], 1: []}

    # Query per label
    for value in [0, 1]:
        label_filter = {
            "must": [
                {"has_id": candidate_ids},
                {"key": "label", "match": {"value": value}}
            ]
        }

        search_result = qdrant_client.query_points(
            collection_name=qdrant_collection_name,
            query=embedding,
            with_payload=True,
            limit=limit,
            query_filter=label_filter,
        ).points

        examples_by_label[value].extend([
            SimilarPost(
                post=point.payload["text"],
                similarity_score=point.score,
                is_hate_speech=point.payload["label"] == 1,
            )
            for point in search_result
            if point.payload is not None
        ])

    # Mix or concatenate
    if mix:
        formatted_examples = []
        max_len = max(len(examples_by_label[0]), len(examples_by_label[1]))
        for i in range(max_len):
            if i < len(examples_by_label[0]):
                formatted_examples.append(examples_by_label[0][i])
            if i < len(examples_by_label[1]):
                formatted_examples.append(examples_by_label[1][i])
    else:
        formatted_examples = examples_by_label[0] + examples_by_label[1]

    if invert:
        formatted_examples = formatted_examples[::-1]

    return formatted_examples


def fetch_random_icl(limit):
    scroll_result, _ = qdrant_client.scroll(
        collection_name=qdrant_collection_name,
        with_payload=True,
        with_vectors=False,
        limit=100000
    )
    search_result = random.sample(scroll_result, min(limit, len(scroll_result)))
    formatted_examples = [
        SimilarPost(post=point.payload['text'], similarity_score=0,
                    is_hate_speech=point.payload['label'] == 1)
        for point in search_result
        if point.payload is not None
    ]
    return formatted_examples


def fetch_qdrant_icl_by_label(post, limit, invert: bool = False, mix: bool = False):
    post = clean_text(post)
    embedding = embedding_model.encode(post, task="text-matching")
    examples_by_label = {0: [], 1: []}
    for value in [0, 1]:
        label_filter = Filter(
            must=[
                FieldCondition(
                    key="label",
                    match=MatchValue(value=value)
                )
            ]
        )
        search_result = qdrant_client.query_points(
            collection_name=qdrant_collection_name,
            query=embedding,
            with_payload=True,
            limit=limit,
            query_filter=label_filter
        ).points
        examples_by_label[value].extend([
            SimilarPost(post=point.payload['text'], similarity_score=point.score,
                        is_hate_speech=point.payload['label'] == 1)
            for point in search_result
            if point.payload is not None
        ])
    if mix:
        # Intercalate examples
        formatted_examples = []
        max_len = max(len(examples_by_label[0]), len(examples_by_label[1]))
        for i in range(max_len):
            if i < len(examples_by_label[0]):
                formatted_examples.append(examples_by_label[0][i])
            if i < len(examples_by_label[1]):
                formatted_examples.append(examples_by_label[1][i])
    else:
        # Just concatenate in order
        formatted_examples = examples_by_label[0] + examples_by_label[1]
    if invert:
        formatted_examples = formatted_examples[::-1]
    return formatted_examples


def main():
    print('Starting...', flush=True)

    args = parse_arguments()

    max_seq_length = 32768
    if args.model.startswith("gemma"):
        max_tokens = 1
        temperature = 1.0
        min_p = 0.0
        top_p = 0.95
        top_k = 64
        do_sample = False
    else:
        max_tokens = 1
        temperature = 0.01
        min_p = None
        top_p = 0.1
        top_k = 5
        do_sample = False

    print('Loading dataset...', flush=True)
    if args.dataset.endswith('.tsv'):
        df = pd.read_csv(f"{PATH}{args.dataset}", sep="\t")
    else:
        df = pd.read_csv(f"{PATH}{args.dataset}")

    if args.start_id is not None:
        df = df[df['id'] > args.start_id].reset_index(drop=True)

    ids = df['id'].to_list()
    sentences = df['text'].to_list()

    model_details = MODEL_MAPPING[args.model]
    print(f"Loading model: {model_details['name']}", flush=True)

    if args.model.startswith("gemma"):
        model, processor = FastModel.from_pretrained(
            model_name=model_details["name"],
            max_seq_length=max_seq_length,
            dtype=None,
            load_in_4bit=True,
            token=hf_token
        )

        processor = get_chat_template(
            processor,
            chat_template=model_details["chat_template"]
        )

        tokenizer = processor.tokenizer
    else:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=model_details["name"],
            max_seq_length=max_seq_length,
            dtype=None,
            load_in_4bit=True,
            token=hf_token
        )

        tokenizer = get_chat_template(
            tokenizer,
            chat_template=model_details["chat_template"],
            mapping={"role": "from", "content": "value", "user": "human", "assistant": "gpt"},
        )

    allowed_outputs = ["True", "False"]
    allowed_token_ids = [tokenizer.convert_tokens_to_ids(tokenizer.tokenize(tok))[0] for tok in allowed_outputs]

    class OnlyAllowTokens(LogitsProcessor):
        def __init__(self, allowed_token_ids):
            self.allowed_token_ids = set(allowed_token_ids)

        def __call__(self, input_ids, scores):
            # Set logits of disallowed tokens to a very low value
            mask = torch.ones_like(scores) * float('-inf')
            for idx in self.allowed_token_ids:
                mask[:, idx] = scores[:, idx]
            return mask

    logits_processor = LogitsProcessorList([
        OnlyAllowTokens(allowed_token_ids)
    ])

    FastLanguageModel.for_inference(model)

    all_results = []
    output_file = f"{PATH}predictions/few-shot/jinaai/{args.model}-{'bm25-' if args.bm25 else ''}-{'intercalated-' if args.mix else ''}{args.output}.csv"
    file_exists = os.path.isfile(output_file)

    for idx, s in tqdm(zip(ids, sentences), desc="Getting ICL examples and running inference", total=len(sentences)):
        icl = []
        examples = []

        if not args.zero_shot:
            if args.synthetic:
                examples = fetch_synthetic_icl(idx, limit=args.icl_examples)
            elif args.static:
                examples = fetch_static_icl(limit=args.icl_examples)
            else:
                if args.random:
                    examples = fetch_random_icl(limit=args.icl_examples)
                elif args.bm25:
                    if args.by_label:
                        examples = rerank_with_dense_by_label(s, limit=args.icl_examples, invert=args.inverse, mix=args.mix)
                    else:
                        examples = rerank_with_dense(s, limit=args.icl_examples, invert=args.inverse)
                elif args.by_label:
                    examples = fetch_qdrant_icl_by_label(s, limit=args.icl_examples)
                else:
                    examples = fetch_qdrant_icl(s, limit=args.icl_examples, invert=args.inverse)
        
            flip_indices = set()
            if args.degrade is not None and args.degrade > 0:
                n_to_flip = int(args.degrade)
                flip_indices = set(random.sample(range(len(examples)), n_to_flip))

            for i, e in enumerate(examples):
                if i in flip_indices:
                    e.is_hate_speech = not e.is_hate_speech
                if args.model.startswith("gemma"):
                    icl.extend([
                        {
                            "role": "user",
                            "content": [{
                                "type": "text",
                                "text": BASE_INSTRUCTION + f"<Message>{e.post}</Message>",
                            }]
                        },
                        {
                            "role": "assistant",
                            "content": [{
                                "type": "text",
                                "text": f"{e.is_hate_speech}",
                            }]
                        }
                    ])
                else:
                    icl.extend([
                        {"from": "human", "value": BASE_INSTRUCTION + f"<Message>{e.post}</Message>"},
                        {"from": "gpt", "value": f"{e.is_hate_speech}"}
                    ])
     
        ### Build message for inference    
        if args.model.startswith("gemma"):
            message = []
            if args.zero_shot:
                message.append({"role": "system", "content": SYSTEM_PROMPT})
            message.extend(icl)
            message.append({
                "role": "user",
                "content": [{
                    "type": "text",
                    "text": BASE_INSTRUCTION + "<Message>" + s + "</Message>",
                }]
            })
        else:
            message = icl + [
                {"from": "human", "value": BASE_INSTRUCTION + "<Message>" + s + "</Message>"}
            ]

        prompts = tokenizer.apply_chat_template(
            message,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to("cuda")

        outputs = model.generate(
            input_ids=inputs['input_ids'],
            attention_mask=inputs['attention_mask'],
            max_new_tokens=max_tokens,
            use_cache=True,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            logits_processor=None if args.model.startswith("qwen") else logits_processor
        )
        result = tokenizer.decode(outputs[0])

        assistant_token = model_details["assistant_token"]
        pad_token = model_details["pad_token"]
        output = extract_after_token(result, assistant_token, pad_token)
        if output is None:
            print(f'INVALID FORMAT {result}', flush=True)

        meta = {"id": idx, "text": s, "icl": examples, f"{args.model}_prediction": output}
        all_results.append(meta)

        batch_df = pd.DataFrame(all_results)
        batch_df.to_csv(
            output_file,
            sep=",",
            index=False,
            mode="a" if file_exists else "w",
            header=not file_exists
        )

        file_exists = True
        all_results.clear()
        print(f"Saved intermediate results to {output_file}!", flush=True)

    if all_results:
        batch_df = pd.DataFrame(all_results)
        batch_df.to_csv(
            output_file,
            sep=",",
            index=False,
            mode="a" if file_exists else "w",
            header=not file_exists
        )
    print(f"Saved results to {output_file}!", flush=True)


if __name__ == "__main__":
    main()
