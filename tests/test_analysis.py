import pytest

from contrastive_om.analysis import relation, token_jaccard
from contrastive_om.ontology import Ontology, OntologyClass


@pytest.fixture
def ont():
    #        root
    #       /    \
    #      a      b
    #     / \      \
    #   a1   a2     b1
    #   |
    #   a1x
    edges = {"a": "root", "b": "root", "a1": "a", "a2": "a", "b1": "b", "a1x": "a1"}
    cls = {k: OntologyClass(iri=k, labels=[k]) for k in ["root", *edges]}
    for child, parent in edges.items():
        cls[child].parents.add(parent)
        cls[parent].children.add(child)
    return Ontology("t", cls)


@pytest.mark.parametrize(
    "pred, gold, expected",
    [
        ("a", "a1", "parent"),  # predicted the gold's parent
        ("a1x", "a1", "child"),
        ("a2", "a1", "sibling"),
        ("root", "a1", "ancestor/descendant (<=3 hops)"),
        ("a1x", "a", "ancestor/descendant (<=3 hops)"),
        ("b1", "a1", "unrelated"),
    ],
)
def test_relation(ont, pred, gold, expected):
    assert relation(ont, pred, gold) == expected


def test_relation_ignores_generic_parents(ont):
    ont.max_parent_fanout = 1  # "a" (2 children) and "root" (2 children) become generic categories
    assert relation(ont, "a2", "a1") == "unrelated"


def test_token_jaccard():
    assert token_jaccard(["dilated cardiomyopathy 1a"], ["dilated cardiomyopathy type 1a"]) == pytest.approx(0.75)
    assert token_jaccard(["x", "lung disease"], ["lung disease"]) == 1.0
    assert token_jaccard(["abc"], ["xyz"]) == 0.0
