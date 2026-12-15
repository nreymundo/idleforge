"""OpenAI image requests over the installed public workflow catalog."""
import base64
from io import BytesIO
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, UploadFile
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.concurrency import run_in_threadpool

import engine
from common import principal

router = APIRouter()


class Options(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    prompt: str = Field(max_length=16000, pattern=r'\S')
    model: str = 'general-generation'
    size: Literal['auto', '1024x1024', '1536x1024', '1024x1536'] = 'auto'
    quality: Literal['auto', 'low', 'medium', 'high'] = 'auto'
    n: int = Field(default=1, ge=1, le=4)
    user: str = Field(default='', max_length=128)
    response_format: Literal['b64_json'] = 'b64_json'
    output_format: Literal['png', 'jpeg', 'webp'] = 'png'
    output_compression: int = Field(default=100, ge=0, le=100)
    background: Literal['auto'] = 'auto'


class Edit(Options):
    model: str = 'image-editing'
    image: UploadFile


def _encode(png, options):
    if options.output_format == 'png':
        return png
    output = BytesIO()
    try:
        with Image.open(BytesIO(base64.b64decode(png, validate=True)), formats=['PNG']) as source:
            image = source.convert('RGB') if options.output_format == 'jpeg' else source
            image.save(output, format=options.output_format, quality=options.output_compression)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(502, 'Could not encode generated image') from exc
    return base64.b64encode(output.getvalue()).decode('ascii')


def _run(owner, options):
    if options.output_format == 'png' and 'output_compression' in options.model_fields_set:
        raise HTTPException(400, 'output_compression requires jpeg or webp')
    if options.model not in engine.published():
        raise HTTPException(404, 'Image model not found')
    body = options.model_dump(include={'prompt', 'size', 'quality', 'n', 'response_format'})
    upload = options.image if isinstance(options, Edit) else None
    result = engine.run(owner, options.model, body, upload=upload, public=True)
    return {'created': result['created'], 'data': [
        {'b64_json': _encode(item['b64_json'], options)} for item in result['data']
    ]}


@router.post('/v1/images/generations')
def generate_images(request: Request, body: Options):
    return _run(principal(request), body)


@router.post('/v1/images/edits', openapi_extra={'requestBody': {'required': True, 'content': {
    'multipart/form-data': {'schema': Edit.model_json_schema()}
}}})
async def edit_images(request: Request):
    if request.headers.get('content-type', '').partition(';')[0].strip().lower() != 'multipart/form-data':
        raise HTTPException(415, 'Upload an image as multipart/form-data')
    async with request.form(max_files=2) as form:
        fields = {}
        for name, value in form.multi_items():
            if name in fields:
                raise HTTPException(400, f'Duplicate field: {name}')
            if name in ('n', 'output_compression') and isinstance(value, str):
                if value.isascii() and value.isdecimal() and len(value) <= 3:
                    value = int(value)
            fields[name] = value
        try:
            options = Edit.model_validate(fields)
        except ValidationError as exc:
            issue = exc.errors()[0]
            raise HTTPException(400, f"{issue['loc'][0]}: {issue['msg']}") from exc
        return await run_in_threadpool(_run, principal(request), options)
