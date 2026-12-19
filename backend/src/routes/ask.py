from fastapi import APIRouter, HTTPException

from src.query_validator import QueryValidationError, validate_query
from src.retriever import ask_query

router = APIRouter()


@router.post("/ask")
def ask(query: str):
    try:
        query = validate_query(query)
    except QueryValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return ask_query(query)
