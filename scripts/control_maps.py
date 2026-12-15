"""Shared ComfyUI control map recipes for the workflow API and private graphs."""

UNION_FILE = 'xinsir-union-sdxl-1.0.safetensors'
UNION_TYPES = {
    'canny': 'canny/lineart/anime_lineart/mlsd',
    'depth': 'depth',
    'openpose': 'openpose',
    'lineart': 'canny/lineart/anime_lineart/mlsd',
    'softedge': 'hed/pidi/scribble/ted',
    'scribble': 'hed/pidi/scribble/ted',
}
_DEPTH = 'depth_anything_v2_vits.pth'
_BOX = 'yolox_l.onnx'
_POSE = 'dw-ll_ucoco_384.onnx'
_ANNOTATORS = 'annotators/lllyasviel/Annotators'
REQUIRED = {
    'canny': [],
    'depth': [f'annotators/depth-anything/Depth-Anything-V2-Small/{_DEPTH}'],
    'openpose': [f'annotators/yzd-v/DWPose/{name}' for name in (_BOX, _POSE)],
    'lineart': [f'{_ANNOTATORS}/{name}.pth' for name in ('sk_model', 'sk_model2')],
    'softedge': [f'{_ANNOTATORS}/ControlNetHED.pth'],
    'scribble': [f'{_ANNOTATORS}/ControlNetHED.pth'],
}


def add_map(add, pixels, mode, resolution):
    if mode == 'canny':
        return add('Canny', image=pixels, low_threshold=0.3, high_threshold=0.7)
    args = dict(image=pixels, resolution=resolution)
    if mode == 'depth':
        return add('DepthAnythingV2Preprocessor', ckpt_name=_DEPTH, **args)
    if mode == 'openpose':
        return add('DWPreprocessor', bbox_detector=_BOX, pose_estimator=_POSE,
                   detect_hand='enable', detect_body='enable', detect_face='enable',
                   scale_stick_for_xinsr_cn='enable', **args)
    if mode == 'lineart':
        return add('LineArtPreprocessor', coarse='disable', **args)
    node = {'softedge': 'HEDPreprocessor', 'scribble': 'FakeScribblePreprocessor'}[mode]
    return add(node, safe='disable', **args)
