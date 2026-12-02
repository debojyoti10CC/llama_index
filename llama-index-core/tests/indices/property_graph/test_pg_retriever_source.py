from llama_index.core.graph_stores.simple_labelled import SimplePropertyGraphStore
from llama_index.core.graph_stores.types import (
    TRIPLET_SOURCE_KEY,
    EntityNode,
    Relation,
)
from llama_index.core.indices.property_graph.sub_retrievers.base import BasePGRetriever
from llama_index.core.schema import NodeRelationship


class _Retriever(BasePGRetriever):
    def retrieve_from_graph(self, query_bundle):  # pragma: no cover
        return []

    async def aretrieve_from_graph(self, query_bundle):  # pragma: no cover
        return []


def test_source_id_comes_from_relation_for_shared_entity() -> None:
    store = SimplePropertyGraphStore()
    # shared subject entity, last written by the second document
    library = EntityNode(name="Harbor Library", properties={TRIPLET_SOURCE_KEY: "doc2"})
    hours = EntityNode(name="9am", properties={TRIPLET_SOURCE_KEY: "doc1"})
    chess = EntityNode(name="Chess Club", properties={TRIPLET_SOURCE_KEY: "doc2"})
    rel1 = Relation(
        label="OPENS_AT",
        source_id=library.id,
        target_id=hours.id,
        properties={TRIPLET_SOURCE_KEY: "doc1"},
    )
    rel2 = Relation(
        label="HOSTS",
        source_id=library.id,
        target_id=chess.id,
        properties={TRIPLET_SOURCE_KEY: "doc2"},
    )
    store.upsert_nodes([library, hours, chess])
    store.upsert_relations([rel1, rel2])

    retriever = _Retriever(graph_store=store, include_text=False)
    triplets = store.get_triplets(entity_names=["Harbor Library"])
    nodes = retriever._get_nodes_with_score(triplets)

    by_text = {
        n.node.text: n.node.relationships[NodeRelationship.SOURCE].node_id
        for n in nodes
    }
    assert by_text == {
        "Harbor Library -> OPENS_AT -> 9am": "doc1",
        "Harbor Library -> HOSTS -> Chess Club": "doc2",
    }


def test_source_id_falls_back_to_subject_entity() -> None:
    store = SimplePropertyGraphStore()
    a = EntityNode(name="A", properties={TRIPLET_SOURCE_KEY: "doc1"})
    b = EntityNode(name="B")
    store.upsert_nodes([a, b])
    store.upsert_relations([Relation(label="R", source_id=a.id, target_id=b.id)])

    retriever = _Retriever(graph_store=store, include_text=False)
    nodes = retriever._get_nodes_with_score(store.get_triplets(entity_names=["A"]))
    assert nodes[0].node.relationships[NodeRelationship.SOURCE].node_id == "doc1"
