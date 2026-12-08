from typing import Any

from fastapi.encoders import jsonable_encoder


def success_response(data: Any = None, message: str | None = None) -> dict[str, Any]:
    response = {
        "status": "success",
        "data": jsonable_encoder(data),
    }
    if message:
        response["message"] = message
    return response


def error_response(message: str, data: Any = None) -> dict[str, Any]:
    return {
        "status": "error",
        "data": jsonable_encoder(data),
        "message": message,
    }
