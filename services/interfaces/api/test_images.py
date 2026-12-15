import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from pydantic import ValidationError

import images


class ImageTests(unittest.TestCase):
    def test_graph_applies_dimensions_to_sampling_and_edit_reference(self):
        graph = images.visual.graph('flux2-klein-4b', 'change the sky', 42, 'output/image',
                                    'ref.png', width=768, height=512, steps=7)
        inputs = {node['class_type']: node['inputs'] for node in graph.values()}
        self.assertEqual(inputs['Flux2Scheduler'], {'width': 768, 'height': 512, 'steps': 7})
        self.assertEqual((inputs['ImageScale']['width'], inputs['ImageScale']['height']), (768, 512))
        self.assertEqual(inputs['LoadImage']['image'], 'ref.png')
        self.assertEqual(inputs['RandomNoise']['noise_seed'], 42)

    def test_generation_rejects_bad_options_before_dispatch(self):
        for options in ({'size': '1536x1536'}, {'size': '512x511'}, {'seed': True},
                        {'params': {'filename_prefix': '../escape'}}, {'model': 'z-image-turbo', 'workflow': 'scene'}):
            with self.subTest(options=options), self.assertRaises(ValidationError):
                images.Generation(prompt='a tree', **options)

    def test_model_availability_checks_auxiliary_weights(self):
        with TemporaryDirectory() as temp, patch.object(images, 'ROOT', Path(temp)):
            entry = images.models()['flux2-klein-4b']
            self.assertFalse(entry['installed'])
            for path in entry['files']:
                file = Path(temp, 'models', path)
                file.parent.mkdir(parents=True, exist_ok=True)
                file.touch()
            self.assertTrue(images.models()['flux2-klein-4b']['installed'])
            Path(temp, 'models', 'visual', 'vae', 'flux2-vae.safetensors').unlink()
            self.assertFalse(images.models()['flux2-klein-4b']['installed'])

    def test_workflow_cannot_expose_an_output_path(self):
        spec = reviewed()
        save = next(key for key, node in spec['graph'].items() if node['class_type'] == 'SaveImage')
        spec['parameters']['path'] = {'kind': 'prompt', 'node': save, 'input': 'filename_prefix'}
        with self.assertRaises(ValueError):
            images._validate_workflow(images.ReviewedWorkflow.model_validate(spec))

    def test_workflow_schema_hides_unreviewed_workflows_and_symlinks(self):
        with TemporaryDirectory() as temp, patch.object(images, 'ROOT', Path(temp)):
            root = Path(temp, 'workflows', 'comfyui')
            root.mkdir(parents=True)
            (root / 'scene.json').write_text(json.dumps(reviewed()))
            (root / 'alias.json').symlink_to(root / 'scene.json')
            (root / 'draft.json').write_text(json.dumps({**reviewed(), 'reviewed': False}))
            self.assertEqual([workflow['id'] for workflow in images.list_workflows()['workflows']], ['scene'])
            with self.assertRaises(HTTPException) as ctx:
                images.workflow_schema('../scene')
            self.assertEqual(ctx.exception.status_code, 404)
            self.assertEqual(images.workflow_schema('scene')['parameters']['caption']['default'], 'original prompt')

    def test_workflow_rejects_read_nodes_and_cycles(self):
        for change in ({'class_type': 'LoadImage', 'inputs': {'image': '../secret.png'}},
                       {'class_type': 'VAEDecode', 'inputs': {'samples': ['2', 0]}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                spec = reviewed()
                first, second = spec['graph']['1'], spec['graph']['2']
                first.update(change)
                second['inputs']['model'] = ['1', 0]
                images._validate_workflow(images.ReviewedWorkflow.model_validate(spec))

    def test_output_must_belong_to_run_and_cannot_follow_symlinks(self):
        with TemporaryDirectory() as temp, patch.object(images, 'ROOT', Path(temp)):
            directory = Path(temp, 'outputs', 'images', 'run')
            directory.mkdir(parents=True)
            image = directory / 'image_00001_.png'
            image.touch()
            record = {'filename': image.name, 'subfolder': 'run', 'type': 'output'}
            self.assertEqual(images._output_path(record, 'run'), image)
            with self.assertRaises(ValueError):
                images._output_path(record, 'other-run')
            symlink = directory / 'link.png'
            symlink.symlink_to(image)
            with self.assertRaises(ValueError):
                images._output_path({**record, 'filename': symlink.name}, 'run')


def reviewed():
    graph = images.visual.graph('z-image-turbo', 'original prompt', 42, 'reviewed/image')
    text_node = next(key for key, node in graph.items() if node['class_type'] == 'CLIPTextEncode')
    return {'reviewed': True, 'graph': graph,
            'parameters': {'caption': {'kind': 'prompt', 'node': text_node, 'input': 'text'}}}
