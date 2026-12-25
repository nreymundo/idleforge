import json
import time
import os
from pathlib import Path
import select
import signal
import socket
import traceback
import threading

from gaming import blocked
import docker
from docker.types import DeviceRequest, Mount


CONFIGS = {'qwen4': 'config.json', 'qwen4-long': 'qwen4-long.json',
           'deepseek41': 'deepseek41.json', 'muse15': 'muse15.json',
           'mistral5': 'mistral5.json'}
# Dedicated single-container backends: model -> (image, args, mount). The images
# carry their own ENTRYPOINT and curl. Fallback-eligible: low or unknown free
# VRAM fails the lease closed (CPU fallback).
NVIDIA_SMI = ['nvidia-smi', '-i', '0', '--query-gpu=memory.free', '--format=csv,noheader,nounits']
DEDICATED = {
    'd3-nano': ('idleforge-d3',
                ['--model', '/models', '--host', '127.0.0.1', '--port', '18081', '--name', 'd3-nano', '--no-warmup', '--verify', 'fast', '--device', 'cuda:0'],
                'models/llm/transformers/d3-nano'),
    'qwen25-coder-fim': ('idleforge-llama-cpp',
                         ['--model', '/models/Qwen2.5-Coder-1.5B.Q8_0.gguf', '--host', '127.0.0.1', '--port', '18081', '--n-gpu-layers', '999', '--ctx-size', '32768', '--parallel', '1'],
                         'models/llm/gguf/Qwen'),
}
PARKABLE = {'qwen4', *DEDICATED}
PARK_TTL = 1800  # Seconds; matches the dedicated routes' ttl in config.yaml.
BUDGETS = {'audiocpp_auto': int(os.getenv('QWEN_AUDIO_FREE_MIB', '0')),
           'comfyui_auto': int(os.getenv('QWEN_COMFY_FREE_MIB', '0')),
           'qwen4': int(os.getenv('QWEN_QWEN4_FREE_MIB', '0')),
           'd3-nano': int(os.getenv('QWEN_D3_FREE_MIB', '0')),
           'qwen25-coder-fim': int(os.getenv('QWEN_FIM_FREE_MIB', '0'))}
LABEL = 'local.ai.lease'
endpoint = Path('/control/lease')
drain = Path('/control/draining')
leased = Path('/control/leased')


def parked_marker(model):
    return Path('/control/parked-' + model)


class WarmQwen:
    # Parked backends keep their weights loaded between leases, one entry per
    # model: [backend, eviction deadline]. Only the main thread changes
    # residency; eviction never grants another lease.
    def __init__(self):
        self.parked = {}
        self.listeners = {}
        self.next_health = 0

    def park(self, backend, model, elapsed):
        # Elapsed idle already accounts for the idle timeout, so every parkable
        # model shares one TTL formula with no separate grace period.
        self.parked[model] = [backend, time.monotonic() + max(0, PARK_TTL - int(elapsed or 0))]
        parked_marker(model).touch()
        print('Parked', model, 'without a relay')

    def evict(self, model):
        entry = self.parked.get(model)
        if entry is None:
            return
        print('Evicting parked', model)
        try:
            entry[0].stop(timeout=30)
            entry[0].remove()
        except docker.errors.NotFound:
            pass
        # Ownership is dropped only after stop/remove; other Docker errors
        # propagate so a failed stop fails the current start closed.
        self.parked.pop(model, None)
        parked_marker(model).unlink(missing_ok=True)

    def try_evict(self, model):
        try:
            self.evict(model)
        except docker.errors.DockerException as exc:
            # Ownership is retained; a later pass retries the eviction.
            print('Evict failed:', exc)

    def evict_all(self):
        for model in list(self.parked):
            self.evict(model)

    def maintain(self):
        for listener, model in self.listeners.items():
            if select.select([listener], [], [], 0)[0]:
                conn, _ = listener.accept()
                with conn:
                    self.try_evict(model)
        now = time.monotonic()
        gaming = blocked(os.getenv('PAUSE_FOR_GAMES'))
        for model, entry in list(self.parked.items()):
            if gaming or now >= entry[1]:
                self.try_evict(model)
        if self.parked and now >= self.next_health:
            self.next_health = now + 5
            for model, entry in list(self.parked.items()):
                try:
                    entry[0].reload()
                    running = entry[0].status == 'running'
                except docker.errors.DockerException:
                    running = False
                if not running:
                    self.try_evict(model)

    def free_vram(self):
        # Any parked backend answers for the GPU; on a first load a transient
        # trusted basalt container does. Unknown headroom is not permission.
        for entry in self.parked.values():
            try:
                result = entry[0].exec_run(NVIDIA_SMI)
                if result.exit_code == 0:
                    return int(result.output)
            except (ValueError, docker.errors.DockerException):
                pass
        try:
            # Basalt's ENTRYPOINT would append a positional command, so override
            # it with nvidia-smi itself; run() blocks and returns the logs.
            output = client.containers.run('idleforge-basalt', entrypoint=NVIDIA_SMI, remove=True, detach=False,
                                           labels={LABEL: 'vram-probe'}, network_mode='none',
                                           user=os.environ['BACKEND_USER'],
                                           device_requests=[DeviceRequest(count=-1, capabilities=[['gpu']])])
            return int(output)
        except (ValueError, docker.errors.DockerException):
            return None

    def prepare(self, model):
        self.maintain()
        entry = self.parked.get(model)
        if entry is not None:
            backend = entry[0]
            backend.reload()
            if backend.status == 'running' and backend.attrs['State']['Health']['Status'] == 'healthy':
                del self.parked[model]
                parked_marker(model).unlink(missing_ok=True)
                print('Reusing', model)
                return backend
            self.evict(model)
        if not self.parked and model not in DEDICATED:
            return None
        budget = BUDGETS.get(model, 0)
        if budget <= 0:
            self.evict_all()
            return None
        free = self.free_vram()
        if model in DEDICATED and (free is None or free < budget):
            # Fail closed: fall back to CPU rather than evict parked workloads.
            print('Rejecting', model, 'on low or unknown free VRAM')
            return False
        if free is not None and free >= budget:
            qwen = self.parked.get('qwen4')
            if qwen and model in ('audiocpp_auto', 'comfyui_auto'):
                # Ordinary media admission caps the parked Qwen4 share at 600s.
                qwen[1] = min(qwen[1], time.monotonic() + 600)
            return None
        self.evict_all()
        return None


warm = WarmQwen()


def cleanup():
    for relay in client.containers.list(all=True, filters={'label': 'local.ai.relay=' + project}):
        relay.remove(force=True)
    Path('/transport/backend').unlink(missing_ok=True)
    parked = {entry[0].id for entry in warm.parked.values()}
    for backend in client.containers.list(all=True, filters={'label': LABEL}):
        if backend.id in parked:
            continue
        print('Releasing', backend.name)
        if backend.labels.get(LABEL) == 'comfyui_auto':
            # POST /prompt returns before generation ends. The router's lease
            # can expire or switch while ComfyUI still owns queued work.
            while backend.status == 'running':
                if backend.attrs['State']['Health']['Status'] == 'starting':
                    break
                result = backend.exec_run(['python', '-c',
                    'import urllib.request; print(urllib.request.urlopen("http://127.0.0.1:18188/queue",timeout=5).read().decode())'])
                if result.exit_code == 0:
                    queue = json.loads(result.output)
                    if not queue['queue_running'] and not queue['queue_pending']:
                        break
                warm.maintain()
                time.sleep(2)
                backend.reload()
        backend.stop(timeout=30)
        backend.remove()
    drain.unlink(missing_ok=True)
    leased.unlink(missing_ok=True)


def serve(conn):
    conn.settimeout(3)
    model = conn.makefile('rb').readline(64).decode('ascii').strip()
    visual = model == 'comfyui_auto'
    speech = model == 'audiocpp_auto'
    if not visual and not speech and model not in CONFIGS and model not in DEDICATED:
        print('Rejected unknown model')
        return
    if blocked(os.getenv('PAUSE_FOR_GAMES')):
        print('Rejected GPU lease during Wine/Proton session:', model)
        conn.sendall(b'G')
        return
    leased.touch()
    backend = warm.prepare(model)
    if backend is False:
        # Fail closed: no byte, so the lease script exits into CPU fallback.
        return
    if backend is None:
        backend = start(model, speech, visual)
    proxy(conn, model, backend, visual, speech)


def start(model, speech, visual):
    print('Starting', model)
    if speech:
        image, args = 'idleforge-audio-tts', ['--ui']
        mounts = [Mount('/models', str(ROOT / 'models/audio/tts'), type='bind', read_only=True),
                  Mount('/music', str(ROOT / 'models/audio/music'), type='bind', read_only=True),
                  Mount('/effects', str(ROOT / 'models/audio/effects'), type='bind', read_only=True),
                  Mount('/config.json', str(ROOT / 'services/audio/audiocpp/tts.json'), type='bind', read_only=True),
                  Mount('/voices', str(ROOT / 'data/audio/voices'), type='bind', read_only=True)]
        check = ['CMD', 'curl', '-fsS', 'http://127.0.0.1:18189/health']
    elif visual:
        image, args = 'idleforge-comfyui', None
        mounts = [Mount('/' + target, str(ROOT / source), type='bind', read_only=target == 'models')
                  for target, source in [('models', 'models/visual'), ('user', 'data/comfyui'),
                                         ('user/default/workflows', 'workflows/comfyui'),
                                         ('input', 'inputs/images'), ('output', 'outputs/images'),
                                         ('cache', 'cache/comfyui')]]
        check = ['CMD', 'python', '-c', 'import urllib.request; urllib.request.urlopen("http://127.0.0.1:18188/system_stats",timeout=5)']
    elif model in DEDICATED:
        image, args, source = DEDICATED[model]
        mounts = [Mount('/models', str(ROOT / source), type='bind', read_only=True)]
        check = ['CMD', 'curl', '-fsS', 'http://127.0.0.1:18081/health']
    else:
        image, args = 'idleforge-basalt', ['--host', '127.0.0.1', '--port', '18081']
        mounts = [Mount('/state', str(ROOT / 'data/basalt' / model), type='bind'),
                  Mount('/state/config.json', str(ROOT / os.environ['BASALT_CONFIG_DIR'] / CONFIGS[model]), type='bind', read_only=True),
                  Mount('/models', str(ROOT / 'models/llm/basalt'), type='bind', read_only=True)]
        check = ['CMD-SHELL', 'curl -fsS http://127.0.0.1:18081/health | grep -Eq \'"loaded"[[:space:]]*:[[:space:]]*true\'']
    name = 'idleforge-inference' + (f'-{model}' if model in PARKABLE else '')
    return client.containers.run(
        image, args, name=name, labels={LABEL: model}, detach=True,
        init=True, stop_signal='SIGINT' if visual else 'SIGTERM',
        network_mode='none', user=os.environ['BACKEND_USER'], environment={'HOME': '/cache' if visual else '/tmp'},
        device_requests=[DeviceRequest(count=-1, capabilities=[['gpu']])], mounts=mounts,
        healthcheck={'test': check, 'interval': 2_000_000_000, 'start_period': 180_000_000_000})


def proxy(conn, model, backend, visual, speech):
    ready = False
    while not select.select([conn], [], [], 1)[0]:
        warm.maintain()
        if blocked(os.getenv('PAUSE_FOR_GAMES')):
            warm.evict_all()
            print('Gaming session detected; draining', model)
            drain.write_text(model)
            if ready:
                # The proxy closes its lease only after admitted responses finish.
                conn.sendall(b'D')
                while not select.select([conn], [], [], 2)[0]:
                    backend.reload()
                    if not backend.attrs['State']['Running']:
                        break
            else:
                conn.sendall(b'G')
            return
        backend.reload()
        state = backend.attrs['State']
        if not state['Running'] or state['Health']['Status'] == 'unhealthy':
            print(backend.logs(tail=8).decode(errors='replace'))
            return
        if not ready and state['Health']['Status'] == 'healthy':
            # Only the router can reach the private loopback via this socket.
            port = 18188 if visual else 18189 if speech else 18081
            relay = client.containers.run(
                project + '-llama-swap', ['UNIX-LISTEN:/transport/backend,fork,mode=0666',
                                         f'TCP4:127.0.0.1:{port}'], entrypoint='socat',
                name=project + '-inference-relay',
                labels={'local.ai.relay': project}, detach=True, user='0:0', cap_drop=['ALL'],
                network_mode='container:' + backend.id,
                mounts=[Mount('/transport', transport, type='volume')])
            deadline = time.monotonic() + 5
            while not Path('/transport/backend').is_socket():
                if time.monotonic() >= deadline:
                    print('GPU relay failed:', relay.logs(tail=3))
                    return
                time.sleep(0.05)
            if blocked(os.getenv('PAUSE_FOR_GAMES')):
                conn.sendall(b'G')
                return
            conn.sendall(b'1')
            ready = True
            if not visual:
                # Startup is covered; only Comfy keeps the marker through cleanup.
                leased.unlink(missing_ok=True)
    # Only a graceful proxy shutdown after draining requests can park a model.
    if ready and model in PARKABLE and any(v > 0 for v in BUDGETS.values()):
        message = b''
        while True:
            try:
                chunk = conn.recv(64)
            except OSError:
                break
            if not chunk:
                break
            message += chunk
        if message[:1] == b'P':
            warm.park(backend, model, message[1:])


def serve_policy(listener):
    # Lease handling can block for the entire duration of a generation.
    while True:
        conn, _ = listener.accept()
        with conn:
            if drain.exists():
                state = b'draining'
            elif blocked(os.getenv('PAUSE_FOR_GAMES')):
                state = b'blocked'
            else:
                state = b'available'
            try:
                conn.sendall(state)
            except (BrokenPipeError, ConnectionResetError):
                pass


def shutdown(*_):
    raise SystemExit


def main():
    global client, ROOT, project, transport
    client = docker.from_env()
    manager = client.containers.get(socket.gethostname())
    # Sibling containers need host paths, not paths inside this container.
    ROOT = Path(manager.labels['com.docker.compose.project.working_dir'])
    project = manager.labels['com.docker.compose.project']
    transport = next(m['Name'] for m in manager.attrs['Mounts'] if m['Destination'] == '/transport')
    for marker in Path('/control').glob('parked-*'):
        marker.unlink(missing_ok=True)
    leased.unlink(missing_ok=True)
    signal.signal(signal.SIGTERM, shutdown)
    endpoint.unlink(missing_ok=True)
    cleanup()
    policy = endpoint.with_name('status')
    policy.unlink(missing_ok=True)
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(str(policy))
    policy.chmod(0o666)
    listener.listen(32)
    threading.Thread(target=serve_policy, args=(listener,), daemon=True).start()
    # Only this thread changes residency. Eviction never grants another lease.
    with socket.socket(socket.AF_UNIX) as server:
        server.bind(str(endpoint))
        endpoint.chmod(0o666)
        server.listen(4)
        evictors = []
        for model in PARKABLE:
            path = endpoint.with_name('evict-' + model)
            path.unlink(missing_ok=True)
            evictor = socket.socket(socket.AF_UNIX)
            evictor.bind(str(path))
            path.chmod(0o666)
            evictor.listen(4)
            evictors.append(evictor)
            warm.listeners[evictor] = model
        try:
            while True:
                warm.maintain()
                if not select.select([server], [], [], 1)[0]:
                    continue
                conn, _ = server.accept()
                with conn:
                    try:
                        serve(conn)
                    except (OSError, UnicodeError, docker.errors.DockerException):
                        traceback.print_exc()
                    finally:
                        cleanup()
        finally:
            for evictor in evictors:
                evictor.close()
            warm.evict_all()


if __name__ == '__main__':
    main()
