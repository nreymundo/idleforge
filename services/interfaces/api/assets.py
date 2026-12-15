"""Read-only visual asset discovery; installed means size-checked, not hashed."""
import sys

from fastapi import APIRouter, HTTPException

from common import ROOT

sys.path.insert(0, str(ROOT / 'scripts'))
import models as inventory
from control_maps import UNION_FILE, UNION_TYPES

CONTROLNET_ID = 'xinsir-union-sdxl'
CONTROLNET_PATH = f'visual/controlnet/{UNION_FILE}'

router = APIRouter(prefix='/idleforge/v1/assets')


def catalog() -> dict:
    result = {}
    for entry in inventory.load_inventory():
        if not entry['path'].startswith('visual/'):
            continue
        try:
            _, size = inventory.local_file(entry['path'])
        except (OSError, ValueError, RuntimeError):
            size = None
        result[entry['id']] = {**entry, 'installed': size == entry['bytes'],
                               'downloadable': inventory.downloadable(entry)}
        if entry['id'] == CONTROLNET_ID and entry['path'] == CONTROLNET_PATH:
            result[CONTROLNET_ID]['controlnet_modes'] = list(UNION_TYPES)
    return result


@router.get('')
def list_assets(type: str | None = None, architecture: str | None = None,
                workflow: str | None = None, installed: bool | None = None,
                compatible_with: str | None = None):
    models = set() if compatible_with is None else {compatible_with}
    if workflow is not None:
        import engine
        models.add(engine.get(workflow)['defaults']['model'])
    return {'assets': [entry for entry in catalog().values()
                       if (type is None or entry['type'] == type)
                       and (architecture is None or entry['architecture'] == architecture)
                       and (installed is None or entry['installed'] == installed)
                       and models.issubset(entry['compatible_models'])]}


@router.get('/{asset_id}')
def details(asset_id: str):
    entry = catalog().get(asset_id)
    if entry is None:
        raise HTTPException(404, 'Unknown asset')
    return entry


@router.get('/{asset_id}/compatible-models')
def compatible_models(asset_id: str):
    return {'id': asset_id, 'models': details(asset_id)['compatible_models']}
