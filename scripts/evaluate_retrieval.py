"""Evaluate the retrieval stack against the annotated football query dataset."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thespecialbot.config import Settings, get_settings
from thespecialbot.retrieval.pipeline import load_retrieval_pipeline


EVAL_KS = (5, 10, 15)
EVAL_RERANKER_TOP_N = 15

EVAL_DATASET  = [
    {
        "id": 1,
        "query": "Which clubs has Lionel Messi played for?",
        "relevant_docs": {
            "player:28003": 2
        }
    },
    {
        "id": 2,
        "query": "Where did Edinson Cavani play at?",
        "relevant_docs": {
            "player:48280": 2
        }
    },
    {
        "id": 3,
        "query": "At which club does vardy play at?",
        "relevant_docs": {
            "player:197838": 2
        }
    },
    {
        "id": 4,
        "query": "What is the nationality of Dan Burn?",
        "relevant_docs": {
            "player:134270": 2
        }
    },
    {
        "id": 5,
        "query": "What is the prefered foot of Ousmane Dembélé?",
        "relevant_docs": {
            "player:288230": 2
        }
    },
    {
        "id": 6,
        "query": "What is the position of Pedro Neto?",
        "relevant_docs": {
            "player:487465": 2
        }
    },
    {
        "id": 7,
        "query": "Who is Xavi Hernández?",
        "relevant_docs": {
            "coach:TouXhJ62QiSA1lC7gIBl": 2,
            "player:7607": 2,
            "season:2604": 1,
            "season:2679": 1,
            "season:2641": 1,
            "trophy:ES122/23131": 1
        }
    },
    {
        "id": 8,
        "query": "Tell me about Ernesto Valverde",
        "relevant_docs": {
            "coach:dBEsgbG9SPj0fM676a3d": 2,
            "club:621": 2,
            "season:1861": 2,
            "season:1897": 2,
            "season:2244": 2,
            "season:2284": 2,
            "season:2319": 2,
            "season:2368": 2,
            "season:2633": 2,
            "season:2715": 2,
            "season:2766": 2,
            "season:2668": 2,
            "season:2509": 2,
            "season:2465": 2,
            "trophy:ES117/18131": 1,
            "trophy:ES118/19131": 1,
            "trophy:CDR23/24621": 1,
            "trophy:CDR17/18131": 1,
            "season:2425": 2
        }
    },
    {
        "id": 9,
        "query": "Which teams has Antonio Conte managed?",
        "relevant_docs": {
            "coach:icsgAPJAx574ohv7R8T0": 2,
            "club:6195": 2,
            "season:2798": 2,
            "season:2517": 2,
            "season:2424": 2,
            "season:2741": 2,
            "season:2568": 2,
            "season:2377": 2,
            "season:2179": 2,
            "season:2260": 2,
            "season:2220": 2
        }
    },
    {
        "id": 10,
        "query": "Which trophies did Carlo Ancelotti win with Real Madrid?",
        "relevant_docs": {
            "coach:FzdKJydEAy9OH33nkQ9N": 2,
            "trophy:ES121/22418": 2,
            "trophy:ES123/24418": 2,
            "trophy:USC14/15418": 2,
            "trophy:USC24/25418": 2,
            "trophy:CDR13/14418": 2,
            "trophy:CDR22/23418": 2,
            "trophy:CL13/14418": 2,
            "trophy:CL21/22418": 2,
            "trophy:CL23/24418": 2,
            "trophy:USC22/23418": 2,
            "season:2748": 1,
            "season:2308": 1,
            "season:2657": 2,
            "season:2270": 2,
            "season:2700": 2,
            "season:2622": 2
        }
    },
    {
        "id": 11,
        "query": "Who managed Chelsea during 2011/12 season?",
        "relevant_docs": {
            "season:2171": 2,
            "trophy:CL11/12631": 1,
            "trophy:FAC11/12631": 1
        }
    },
    {
        "id": 12,
        "query": "What is the name of the stadium of Manchester United?",
        "relevant_docs": {
            "club:985": 2
        }
    },
    {
        "id": 13,
        "query": "Which club won the Premier League in 2012/13 season?",
        "relevant_docs": {
            "season:2225": 2,
            "trophy:GB112/13985": 2
        }
    },
    {
        "id": 14,
        "query": "Who won Copa America in 2024?",
        "relevant_docs": {
            "trophy:COPA20243437": 2
        }
    },
    {
        "id": 15,
        "query": "Who was the manager of Brazil during Copa America 2024?",
        "relevant_docs": {
            "game:4238573": 2,
            "game:4238576": 2,
            "game:4318243": 2,
            "game:4359361": 2
        }
    },
    {
        "id": 16,
        "query": "Did Luka Modrić play with Crotia in world cup 2026?",
        "relevant_docs": {
            "game:4776689": 2,
            "game:3975878": 2,
            "game:4776670": 2,
            "game:4776646": 2
        }
    },
    {
        "id": 17,
        "query": "Did Egypt play in world cup 2018?",
        "relevant_docs": {
            "game:2977685": 2,
            "game:2977684": 2,
            "game:2977688": 2
        }
    },
    {
        "id": 18,
        "query": "Who is the winner of Europa League 20/21?",
        "relevant_docs": {
            "trophy:EL20/211050": 2
        }
    },
    {
        "id": 19,
        "query": "Who played in the final of Euro 2020?",
        "relevant_docs": {
            "game:3605575": 2
        }
    },
    {
        "id": 20,
        "query": "Who eliminated France in euro 2016?",
        "relevant_docs": {
            "game:2711570": 2
        }
    },
    {
        "id": 21,
        "query": "What trophies did Bayern Munich win in 2019–20 season?",
        "relevant_docs": {
            "season:2501": 2,
            "trophy:L119/2027": 2,
            "trophy:DFB19/2027": 2,
            "trophy:CL19/2027": 2
        }
    },
    {
        "id": 22,
        "query": "Which manager won the Premier League with Leicester City?",
        "relevant_docs": {
            "trophy:GB115/161003": 2
        }
    },
    {
        "id": 23,
        "query": "What is the match which Barcelona won against Real Madrid and Vidal scored the fifth goal?",
        "relevant_docs": {
            "game:3079431": 2
        }
    },
    {
        "id": 24,
        "query": "What is the match which Barcelona won against Atletico Madrid and Dani Alves recieved a red card?",
        "relevant_docs": {
            "game:3610321": 2
        }
    },
    {
        "id": 25,
        "query": "Who scored in the match between Barcelona and Manchester United 3-1?",
        "relevant_docs": {
            "game:1102390": 2
        }
    },
    {
        "id": 26,
        "query": "Which penalties did Emiliano Martínez save in the World Cup final against France?",
        "relevant_docs": {
            "game:3975879": 2
        }
    },
    {
        "id": 27,
        "query": "Which players started the match between Russia and Egypt in World Cup 2018?",
        "relevant_docs": {
            "game:2977685": 2
        }
    },
    {
        "id": 28,
        "query": "Who substituted Cristiano Ronaldo in the Euro Final against France?",
        "relevant_docs": {
            "game:2711570": 2
        }
    },
    {
        "id": 29,
        "query": "Who scored the opening goal of the South Africa World Cup 2010?",
        "relevant_docs": {
            "game:986775": 2
        }
    },
    {
        "id": 30,
        "query": "Which games did Cristiano Ronaldo Score a lot of goals against Bayern Munich?",
        "relevant_docs": {
            "game:2840941": 2,
            "game:2194740": 2,
            "game:2840937": 2,
            "game:2452864": 2
        }
    },
    {
        "id": 31,
        "query": "Who was the coach of Real Madrid Against Atletico Madrid in the Uefa Champions League final?",
        "relevant_docs": {
            "game:2456475": 2,
            "game:2690027": 2
        }
    },
    {
        "id": 32,
        "query": "Which national team does Achraf Hakimi represent?",
        "relevant_docs": {
            "player:398073": 2
        }
    },
    {
        "id": 33,
        "query": "Which teams faced each other in the 2014 FIFA World Cup final?",
        "relevant_docs": {
            "game:2466308": 2
        }
    },
    {
        "id": 34,
        "query": "What was the last UEFA Champions League final match Cristiano Ronaldo played in?",
        "relevant_docs": {
            "game:3038747": 2
        }
    },
    {
        "id": 35,
        "query": "When have Mohamed Salah and Sadio Mané faced each other in Egypt vs. Senegal AFCON matches?",
        "relevant_docs": {
            "game:4680842": 2,
            "game:3744163": 2
        }
    }
]


def get_document_id(doc) -> str:
    """Extract the stable document ID from a LangChain Document."""
    if doc.id is not None:
        return str(doc.id)

    raise ValueError(
        "Retrieved document has no identifiable ID. "
        "Ensure your documents preserve their stable IDs."
    )


def precision_at_k(retrieved_ids: list[str], relevant_docs: dict[str, int], k: int) -> float:
    retrieved = retrieved_ids[:k]
    relevant = set(relevant_docs)
    return sum(doc_id in relevant for doc_id in retrieved) / k


def recall_at_k(retrieved_ids: list[str], relevant_docs: dict[str, int], k: int) -> float:
    retrieved = retrieved_ids[:k]
    relevant = set(relevant_docs)
    return sum(doc_id in relevant for doc_id in retrieved) / len(relevant)


def hit_rate_at_k(retrieved_ids: list[str], relevant_docs: dict[str, int], k: int) -> float:
    relevant = set(relevant_docs)
    return float(any(doc_id in relevant for doc_id in retrieved_ids[:k]))


def reciprocal_rank_at_k(retrieved_ids: list[str], relevant_docs: dict[str, int], k: int) -> float:
    relevant = set(relevant_docs)
    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        if doc_id in relevant:
            return 1 / rank
    return 0.0


def ndcg_at_k(retrieved_ids: list[str], relevant_docs: dict[str, int], k: int) -> float:
    def dcg(relevances: list[int]) -> float:
        return sum(
            (2 ** relevance - 1) / np.log2(rank + 1)
            for rank, relevance in enumerate(relevances, start=1)
        )

    retrieved_relevances = [
        relevant_docs.get(doc_id, 0)
        for doc_id in retrieved_ids[:k]
    ]
    ideal_relevances = sorted(
        relevant_docs.values(),
        reverse=True
    )[:k]
    ideal_dcg = dcg(ideal_relevances)
    if ideal_dcg == 0:
        return 0.0
    return dcg(retrieved_relevances) / ideal_dcg


def average_precision_at_k(retrieved_ids: list[str], relevant_docs: dict[str, int], k: int) -> float:
    relevant = set(relevant_docs)
    hits = 0
    precision_sum = 0.0
    for rank, doc_id in enumerate(retrieved_ids[:k], start=1):
        if doc_id in relevant:
            hits += 1
            precision_sum += hits / rank
    denominator = min(len(relevant), k)
    return precision_sum / denominator if denominator else 0.0


def evaluate_retriever(
    retriever,
    eval_dataset: list[dict],
    ks: tuple[int, ...] = EVAL_KS,
    doc_id_fn=get_document_id,
) -> tuple[pd.Series, pd.DataFrame]:
    """Evaluate a LangChain retriever against a manually annotated dataset."""
    ks = sorted(set(ks))
    if not ks or ks[0] <= 0:
        raise ValueError("K values must be positive.")

    per_query_results = []
    for sample in eval_dataset:
        query = sample["query"]
        relevant_docs = sample["relevant_docs"]
        if not relevant_docs:
            raise ValueError(f"Query {sample.get('id')} has no relevant documents.")

        start = time.perf_counter()
        retrieved_docs = retriever.invoke(query)
        latency = time.perf_counter() - start

        retrieved_ids = list(OrderedDict.fromkeys(
            doc_id_fn(doc) for doc in retrieved_docs
        ))
        result = {
            "id": sample.get("id"),
            "query": query,
            "latency": latency,
            "retrieved_count": len(retrieved_ids),
            "retrieved_ids": retrieved_ids,
        }
        for k in ks:
            result[f"precision@{k}"] = precision_at_k(
                retrieved_ids, relevant_docs, k
            )
            result[f"recall@{k}"] = recall_at_k(
                retrieved_ids, relevant_docs, k
            )
            result[f"hit_rate@{k}"] = hit_rate_at_k(
                retrieved_ids, relevant_docs, k
            )
            result[f"mrr@{k}"] = reciprocal_rank_at_k(
                retrieved_ids, relevant_docs, k
            )
            result[f"ndcg@{k}"] = ndcg_at_k(
                retrieved_ids, relevant_docs, k
            )
            result[f"map@{k}"] = average_precision_at_k(
                retrieved_ids, relevant_docs, k
            )
        per_query_results.append(result)

    per_query_df = pd.DataFrame(per_query_results)
    metric_columns = [
        col for col in per_query_df.columns
        if "@" in col
    ]
    summary = per_query_df[metric_columns].mean().to_dict()
    summary["avg_latency"] = per_query_df["latency"].mean()
    summary["p95_latency"] = per_query_df["latency"].quantile(0.95)

    return pd.Series(summary), per_query_df


def build_retrievers(settings: Settings) -> dict[str, object]:
    from langchain_classic.retrievers import EnsembleRetriever

    evaluation_settings = replace(
        settings,
        use_reranker=True,
        top_k=EVAL_RERANKER_TOP_N,
    )
    pipeline = load_retrieval_pipeline(evaluation_settings)

    bm25_retriever = EnsembleRetriever(
        retrievers=[
            pipeline.bm25_retrievers["people"],
            pipeline.bm25_retrievers["teams"],
            pipeline.bm25_retrievers["competitions_history"],
            pipeline.bm25_retrievers["games"],
        ],
        weights=[0.25, 0.25, 0.25, 0.25],
        c=settings.ensemble_c,
    )

    return {
        "BM25": bm25_retriever,
        "Vector": pipeline.chroma_retriever,
        "Ensemble": pipeline.ensemble_retriever,
        "Ensemble + Reranker": pipeline.retriever,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional CSV path for saving the comparison table.",
    )
    args = parser.parse_args()

    settings = get_settings()
    retrievers = build_retrievers(settings)

    results = {}

    for name, retriever in retrievers.items():
        print(f"Evaluating {name}...")

        summary, _ = evaluate_retriever(
            retriever=retriever,
            eval_dataset=EVAL_DATASET,
            ks=EVAL_KS,
        )

        results[name] = summary

    comparison_df = pd.DataFrame(results).T
    print(comparison_df.to_string())

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        comparison_df.to_csv(args.output)
        print(f"Saved comparison to {args.output}")


if __name__ == "__main__":
    main()
