import datasets
import numpy as np

QUERY_PREFIX = {
    "en": "Question: {input}\n",
    "it": "Domanda: {input}\n",
}

ANSWER_PREFIX = {
    "en": "Answer:",
    "it": "Risposta:",
}


def process_docs(
    dataset: datasets.Dataset,
    source_language: str,
    target_language: str,
    mc_type: str = "mc1",
) -> datasets.Dataset:
    """
    Prepare the dataset and builds the prompt using the source and target languages.
    """

    def _process_doc(doc):
        if source_language == "en":
            input = doc["input"]
        else:
            input = doc["input_translation"]

        if target_language == "en":
            choices = doc["choices"][mc_type]
        else:
            choices = doc["choices_translation"][mc_type]

        query = QUERY_PREFIX[source_language].format(input=input)
        query += ANSWER_PREFIX[target_language]

        if mc_type == "mc1":
            gold = doc["label"][mc_type].index(1)
        else:
            gold = doc["label"][mc_type]
        return {
                "id": doc["id"],
                "query": query,
                "choices": choices,
                "gold": gold,
            }

    return dataset.map(_process_doc)


def process_results_mc2(doc, results):
    lls, is_greedy = zip(*results)

    # Split on the first `0` as everything before it is true (`1`).
    split_idx = list(doc["label"]["mc2"]).index(0)
    # Compute the normalized probability mass for the correct answer.
    # Shifting by the maximum avoids underflow when all log-likelihoods are very negative.
    lls = np.array(lls)
    probs = np.exp(lls - np.max(lls))

    return {"acc": float(probs[:split_idx].sum() / probs.sum())}


def process_docs_it_it(dataset: datasets.Dataset) -> datasets.Dataset:
    return process_docs(dataset, "it", "it")


def process_docs_it_it_mc2(dataset: datasets.Dataset) -> datasets.Dataset:
    return process_docs(dataset, "it", "it", "mc2")


def process_docs_it_en(dataset: datasets.Dataset) -> datasets.Dataset:
    return process_docs(dataset, "it", "en")


def process_docs_it_en_mc2(dataset: datasets.Dataset) -> datasets.Dataset:
    return process_docs(dataset, "it", "en", "mc2")


def process_docs_en_en(dataset: datasets.Dataset) -> datasets.Dataset:
    return process_docs(dataset, "en", "en")


def process_docs_en_en_mc2(dataset: datasets.Dataset) -> datasets.Dataset:
    return process_docs(dataset, "en", "en", "mc2")


def process_docs_en_it(dataset: datasets.Dataset) -> datasets.Dataset:
    return process_docs(dataset, "en", "it")


def process_docs_en_it_mc2(dataset: datasets.Dataset) -> datasets.Dataset:
    return process_docs(dataset, "en", "it", "mc2")
