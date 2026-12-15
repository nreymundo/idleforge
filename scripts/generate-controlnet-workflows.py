#!/usr/bin/env python3
"""Generate private editable SDXL ControlNet and map-only ComfyUI workflows."""

import argparse
import json
from graphlib import TopologicalSorter
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from control_maps import UNION_FILE, UNION_TYPES, add_map


WORKFLOWS = Path(__file__).resolve().parents[1] / 'workflows' / 'comfyui'
TEMPLATES = {
    'Juggernaut XL': '10 - Juggernaut XL v9.json',
    'Illustrious XL': '11 - Illustrious XL v0.1.json',
}
RESOLUTION = 1024
IMAGE = (('image', 'IMAGE'),)
# ComfyUI editor format stores widget values positionally, unlike the API format.
# Each schema lists socket inputs, editable widgets, and output slots in UI order.
NODES = {
    'LoadImage': ((), ('image', 'upload'), ('IMAGE', 'MASK')),
    'Canny': (IMAGE, ('low_threshold', 'high_threshold'), ('IMAGE',)),
    'DepthAnythingV2Preprocessor': (IMAGE, ('ckpt_name', 'resolution'), ('IMAGE',)),
    'DWPreprocessor': (IMAGE, ('detect_hand', 'detect_body', 'detect_face', 'resolution',
                               'bbox_detector', 'pose_estimator', 'scale_stick_for_xinsr_cn'),
                       ('IMAGE', 'POSE_KEYPOINT')),
    'LineArtPreprocessor': (IMAGE, ('coarse', 'resolution'), ('IMAGE',)),
    'HEDPreprocessor': (IMAGE, ('safe', 'resolution'), ('IMAGE',)),
    'FakeScribblePreprocessor': (IMAGE, ('safe', 'resolution'), ('IMAGE',)),
    'ControlNetLoader': ((), ('control_net_name',), ('CONTROL_NET',)),
    'SetUnionControlNetType': ((('control_net', 'CONTROL_NET'),), ('type',), ('CONTROL_NET',)),
    'ControlNetApplyAdvanced': ((('positive', 'CONDITIONING'), ('negative', 'CONDITIONING'),
                                ('control_net', 'CONTROL_NET'), *IMAGE, ('vae', 'VAE')),
                               ('strength', 'start_percent', 'end_percent'), ('positive', 'negative')),
    'PreviewImage': ((('images', 'IMAGE'),), (), ()),
    'MarkdownNote': ((), ('text',), ()),
    'SaveImage': ((('images', 'IMAGE'),), ('filename_prefix',), ()),
}


class Workflow:
    def __init__(self, title, template=None):
        self.data = template if template is not None else {
            'version': 0.4, 'last_node_id': 0, 'last_link_id': 0,
            'nodes': [], 'links': [], 'groups': [], 'config': {},
        }
        self.data.update(id=str(uuid5(NAMESPACE_URL, f'idleforge/controlnet/{title}')),
                         revision=0, extra={'ds': {'scale': 0.54, 'offset': [70, 95]}})
        self.nodes = {node['id']: node for node in self.data['nodes']}
        self.links = {link[0]: link for link in self.data['links']}

    def add(self, node_type, /, **inputs):
        sockets, widgets, outputs = NODES[node_type]
        node_id = self.data['last_node_id'] = self.data['last_node_id'] + 1
        node = {
            'id': node_id, 'type': node_type, 'pos': [0, 0], 'size': [340, 170],
            'order': len(self.nodes), 'mode': 0, 'flags': {},
            'inputs': [dict(name=name, type=kind, link=None) for name, kind in sockets],
            'outputs': [dict(name=name, type='CONDITIONING' if name in ('positive', 'negative') else name,
                             links=[], slot_index=slot) for slot, name in enumerate(outputs)],
            'properties': {'Node name for S&R': node_type},
            'widgets_values': [inputs.pop(name) for name in widgets],
        }
        self.nodes[node_id] = node
        self.data['nodes'].append(node)
        for name, source in inputs.items():
            self.connect(source, node_id, name)
        return [node_id, 0]

    def connect(self, source, target, name):
        origin, output_slot = source
        output = self.nodes[origin]['outputs'][output_slot]
        input_slot, entry = next((i, entry) for i, entry in enumerate(self.nodes[target]['inputs'])
                                 if entry['name'] == name)
        if entry['link'] is not None:
            old = self.links.pop(entry['link'])
            self.nodes[old[1]]['outputs'][old[2]]['links'].remove(old[0])
        link_id = self.data['last_link_id'] = self.data['last_link_id'] + 1
        self.links[link_id] = [link_id, origin, output_slot, target, input_slot, output['type']]
        entry['link'] = link_id
        output['links'].append(link_id)

    def place(self, node_id, x, y, width, height, title=None):
        node = self.nodes[node_id]
        node.update(pos=[x, y], size=[width, height])
        if title is not None:
            node['title'] = title

    def group(self, title, color, *node_ids):
        members = [self.nodes[node_id] for node_id in node_ids]
        x = min(node['pos'][0] for node in members) - 25
        y = min(node['pos'][1] for node in members) - 65
        right = max(node['pos'][0] + node['size'][0] for node in members) + 25
        bottom = max(node['pos'][1] + node['size'][1] for node in members) + 25
        groups = self.data['groups']
        groups.append({'id': len(groups) + 1, 'title': title, 'color': color,
                       'bounding': [x, y, right - x, bottom - y], 'font_size': 24, 'flags': {}})

    def write(self, path):
        self.data['links'] = list(self.links.values())
        # Put consumers after their dependencies when opening the editable workflow.
        dependencies = {node_id: set() for node_id in self.nodes}
        for _, origin, _, target, _, _ in self.links.values():
            dependencies[target].add(origin)
        for order, node_id in enumerate(TopologicalSorter(dependencies).static_order()):
            self.nodes[node_id]['order'] = order
        path.write_text(json.dumps(self.data, indent=2) + '\n')


def control_source(graph, mode, label, *, map_only=False):
    source = graph.add('LoadImage', image='', upload='image')
    pixels = add_map(graph.add, source, mode, RESOLUTION)
    graph.place(source[0], 0, 0, 340, 360, 'Source image | Choose or upload')
    graph.place(pixels[0], 405, 0, 360, 205, f'{label} | Preprocess')
    members = [source[0], pixels[0]]
    if map_only:
        output = graph.add('SaveImage', images=pixels, filename_prefix=f'ControlNet/Maps/{mode}')
        graph.place(output[0], 830, 0, 340, 360, 'Save control map')
    else:
        output = graph.add('PreviewImage', images=pixels)
        graph.place(output[0], 830, 0, 340, 360, 'Control map preview')
        note = graph.add('MarkdownNote', text='**Already have a control map?**\n\nLoad it in the source node. '
                         'Connect its IMAGE output directly to **Control strength and schedule** and '
                         '**Control map preview**, replacing both preprocessor links. Leave **Union mode** unchanged.')
        graph.place(note[0], 405, 265, 360, 125, 'Use a prepared map')
        members.append(note[0])
    graph.group(f'{label} | Source and preprocessor', '#345f71', *members, output[0])
    return pixels


def guided_workflow(title, template_path, mode, label):
    graph = Workflow(title, json.loads(template_path.read_text()))
    model, positive, negative, sampler, decode, save = 6, 7, 8, 10, 11, 12
    pixels = control_source(graph, mode, label)
    union = graph.add('ControlNetLoader', control_net_name=UNION_FILE)
    typed = graph.add('SetUnionControlNetType', control_net=union, type=UNION_TYPES[mode])
    applied = graph.add('ControlNetApplyAdvanced', positive=[positive, 0], negative=[negative, 0],
                        control_net=typed, image=pixels, vae=[model, 2],
                        strength=0.8, start_percent=0.0, end_percent=1.0)
    graph.connect(applied, sampler, 'positive')
    graph.connect([applied[0], 1], sampler, 'negative')
    graph.place(union[0], 1240, 0, 385, 100, 'Xinsir Union SDXL')
    graph.place(typed[0], 1240, 175, 385, 110, 'Union mode')
    graph.place(applied[0], 1690, 0, 340, 300, 'Control strength and schedule')
    graph.group('Union ControlNet', '#48684b', union[0], typed[0], applied[0])

    for node_id, x, y, width, height in (
        (1, 0, 490, 340, 190), (2, 0, 755, 160, 90), (3, 180, 755, 160, 90),
        (4, 0, 905, 160, 90), (5, 180, 905, 160, 90),
        (model, 415, 490, 350, 100), (positive, 830, 490, 340, 130),
        (negative, 830, 685, 340, 175), (9, 415, 665, 350, 160),
        (sampler, 1240, 490, 385, 330), (decode, 1690, 490, 340, 115),
        (save, 2095, 490, 380, 420),
    ):
        graph.place(node_id, x, y, width, height)
    graph.group('Generation inputs', '#575378', 1, 2, 3, 4, 5)
    graph.group('SDXL checkpoint and conditioning', '#665742', model, positive, negative, 9)
    graph.group('Sampling and output', '#535c70', sampler, decode, save)
    prefix = graph.nodes[save]['widgets_values'][0].split('/')[-1]
    graph.nodes[save]['widgets_values'][0] = f'ControlNet/{prefix}/{mode}'
    return graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--overwrite', action='store_true', help='replace previously generated variants')
    args = parser.parse_args()
    destination = WORKFLOWS / 'ControlNet'
    destination.mkdir(exist_ok=True)
    for mode in UNION_TYPES:
        label = 'OpenPose' if mode == 'openpose' else mode.capitalize()
        title = f'{label} - Prepare Map'
        path = destination / f'{title}.json'
        if args.overwrite or not path.exists():
            graph = Workflow(title)
            control_source(graph, mode, label, map_only=True)
            graph.write(path)
        for checkpoint, template in TEMPLATES.items():
            title = f'{checkpoint} - {label}'
            path = destination / f'{title}.json'
            if args.overwrite or not path.exists():
                guided_workflow(title, WORKFLOWS / template, mode, label).write(path)


if __name__ == '__main__':
    main()
