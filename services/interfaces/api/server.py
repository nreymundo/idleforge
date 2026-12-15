"""One API worker owns the durable queue; inference is always delegated."""
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI, Request, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBearer
from starlette.exceptions import HTTPException

import audio
import assets
import engine
import images
import public_images
import workflow_store
import openai_routes
import registry
import store
from common import authorize, load_keys


@asynccontextmanager
async def lifespan(app):
    store.startup()
    try:
        yield
    finally:
        store.shutdown()


app = FastAPI(title='Idleforge API', version='1.0.0', lifespan=lifespan,
              swagger_ui_parameters={'validatorUrl': None}, redoc_url=None)
app.state.keys = load_keys()


@app.get('/health')
def health():
    return {'status': 'ok'}


async def authenticate(request: Request, token=Security(HTTPBearer(auto_error=False))):
    authorize(request, request.app.state.keys)


@app.exception_handler(HTTPException)
async def error(request, exc):
    status = exc.status_code
    message = exc.detail
    if isinstance(message, dict) and 'error' in message:
        return JSONResponse(message, status_code=status, headers=exc.headers)
    kind = {401: 'authentication_error', 403: 'permission_error', 429: 'rate_limit_error'}.get(
        status, 'server_error' if status >= 500 else 'invalid_request_error')
    return JSONResponse({'error': {'message': str(message), 'type': kind, 'param': None, 'code': None}},
                        status_code=status, headers=exc.headers)


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    issue = exc.errors()[0]
    field = '.'.join(map(str, issue['loc'][1:])) or 'request'
    return await error(request, HTTPException(400, f"{field}: {issue['msg']}"))


@app.exception_handler(httpx.HTTPError)
async def unavailable(request, exc):
    if isinstance(exc, httpx.TimeoutException):
        return await error(request, HTTPException(504, 'Inference service timed out'))
    return await error(request, HTTPException(502, 'Inference service unavailable'))


for module in (openai_routes, public_images, images, assets, engine, workflow_store, registry, audio, store):
    app.include_router(module.router, dependencies=[Depends(authenticate)])
