from groundwork.bm25 import BM25
from groundwork.text import find_citations, query_terms, split_sentences, strip_citations, tokenize


def test_tokenize_folds_plurals_and_verb_forms():
    assert tokenize("Deploys deploying deployed") == ["deploy", "deploy", "deploy"]
    assert "the" not in tokenize("the deploy")
    assert tokenize("access") == ["access"]  # double s is not a plural


def test_query_terms_drop_question_framing():
    assert query_terms("How long does production access last?") == ["production", "access"]


def test_split_sentences_keeps_list_numbers_with_their_item():
    text = "1. Merge to main.\n2. Deploy it. Then wait."
    assert split_sentences(text) == ["1. Merge to main.", "2. Deploy it.", "Then wait."]


def test_citations_are_parsed_in_order_and_deduplicated():
    assert find_citations("A [2]. B [1, 3]. C [2].") == [2, 1, 3]
    assert strip_citations("A [2]. B [1, 3].") == "A . B ."


def test_bm25_ranks_the_relevant_document_first_and_round_trips():
    docs = [tokenize(t) for t in ["rollback a deploy quickly", "coffee machine notes", "deploy windows"]]
    bm25 = BM25().fit(docs)
    top = bm25.top(tokenize("how to rollback"), 3)
    assert top[0][0] == 0
    restored = BM25.from_dict(bm25.to_dict())
    assert restored.top(tokenize("deploy"), 3) == bm25.top(tokenize("deploy"), 3)


def test_unknown_terms_get_maximum_idf():
    bm25 = BM25().fit([["a"], ["b"]])
    assert bm25.term_idf("zzz") >= bm25.term_idf("a")
