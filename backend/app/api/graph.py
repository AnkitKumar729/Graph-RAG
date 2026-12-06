import logging
from fastapi import APIRouter, HTTPException, Query
from app.graph.normalize import entity_key
from app.graph.visualization import facts_to_elements
from app.services.dependencies import get_graph_store

logger = logging.getLogger(__name__)

router = APIRouter()

@router.get("/stats")
def graph_stats():
    store = get_graph_store()
    return {"backend": store.backend, **store.stats()}

@router.get("/subgraph/{entity_name}")
def get_subgraph(entity_name: str, depth: int = Query(2, ge=1, le=3)):
    """
    Returns a subgraph around a specific entity for Cytoscape.js visualization.
    """
    store = get_graph_store()
    key = entity_key(entity_name)
    known = store.entities()
    if key not in known:
        # fall back to a partial match, e.g. "rahul" -> "rahul sharma"
        matches = [k for k in known if key and key in k]
        if not matches:
            return []
        key = min(matches, key=len)
    try:
        facts = store.expand([key], depth, 60)
    except Exception as e:
        logger.error("Graph query error: %s", e)
        raise HTTPException(status_code=500, detail=f"Graph query error: {e}")
    return facts_to_elements(facts, {key: known[key]})

@router.get("/full")
def full_graph(limit: int = Query(300, ge=1, le=2000)):
    """The whole entity graph (entity-entity relationships), for the overview visualization."""
    return facts_to_elements(get_graph_store().all_facts(limit))

@router.get("/entities")
def list_entities(limit: int = Query(200, ge=1, le=5000)):
    """List all entity nodes in the graph (most connected first)."""
    return get_graph_store().list_entities(limit)
