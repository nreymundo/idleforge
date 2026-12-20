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


CONFIGS = {'qwen4': 'config.json', 'qwen4-balanced': 'qwen4-balanced.json',
           'qwen4-full': 'qwen4-full.json', 'qwen38-flash': 'qwen38-flash.json',
           'deepseek41': 'deepseek41.json', 'muse15': 'muse15.json',
           'mistral5': 'mistral5.json'}
BUDGETS = {'audiocpp_auto': int(os.getenv('QWEN_AUDIO_FREE_MIB', '0')),
           'comfyui_auto': int(os.getenv('QWEN_COMFY_FREE_MIB', '0'))}
LABEL = 'local.ai.lease'
endpoint = Path('/control/lease')
drain = Path('/control/draining')
parked_marker = Path('/control/parked-qwen4')


class WarmQwen:
    backend = None
    expires = 0
    listener = None

    def park(self, backend):
        self.backend = backend
        # A route exit may just be llama-swap's idle timeout, not a swap.
        self.expires = time.monotonic() + 10
        self.next_health = 0
        self.sharing = False
        parked_marker.touch()
        print('Parked qwen4 without a relay')

    def evict(self):
        if self.backend is not None:
            print('Evicting parked qwen4')
            self.backend.stop(timeout=30)
            self.backend.remove()
            self.backend = None
            parked_marker.unlink(missing_ok=True)

    def maintain(self):
        if self.listener and select.select([self.listener], [], [], 0)[0]:
            conn, _ = self.listener.accept()
            with conn:
                self.evict()
        if self.backend is None:
            return
        now = time.monotonic()
        if now >= self.expires or blocked(os.getenv('PAUSE_FOR_GAMES')):
            self.evict()
        elif now >= self.next_health:
            self.next_health = now + 5
            self.backend.reload()
            if self.backend.status != 'running':
                self.evict()

    def prepare(self, model):
        self.maintain()
        if self.backend is None:
            return None
        self.backend.reload()
        if self.backend.status == 'running' and self.backend.attrs['State']['Health']['Status'] == 'healthy':
            if model == 'qwen4':
                backend, self.backend = self.backend, None
                parked_marker.unlink(missing_ok=True)
                print('Reusing qwen4')
                return backend
            required = BUDGETS.get(model, 0)
            if required > 0:
                try:
                    result = self.backend.exec_run(['nvidia-smi', '-i', '0', '--query-gpu=memory.free',
                                                    '--format=csv,noheader,nounits'])
                    if result.exit_code == 0 and int(result.output) >= required:
                        if not self.sharing:
                            self.expires = time.monotonic() + 600
                            self.sharing = True
                        return None
                except (ValueError, docker.errors.DockerException):
                    pass  # Unknown headroom is not permission to share.
        self.evict()
        return None


warm = WarmQwen()


def cleanup():
    for relay in client.containers.list(all=True, filters={'label': 'local.ai.relay=' + project}):
        relay.remove(force=True)
    Path('/transport/backend').unlink(missing_ok=True)
    parked = warm.backend.id if warm.backend else None
    for backend in client.containers.list(all=True, filters={'label': LABEL}):
        if backend.id == parked:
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


def serve(conn):
    conn.settimeout(3)
    model = conn.makefile('rb').readline(64).decode('ascii').strip()
    visual = model == 'comfyui_auto'
    speech = model == 'audiocpp_auto'
    if not visual and not speech and model not in CONFIGS:
        print('Rejected unknown model')
        return
    if blocked(os.getenv('PAUSE_FOR_GAMES')):
        print('Rejected GPU lease during Wine/Proton session:', model)
        conn.sendall(b'G')
        return
    backend = warm.prepare(model)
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
    else:
        image, args = 'idleforge-basalt', ['--host', '127.0.0.1', '--port', '18081']
        mounts = [Mount('/state', str(ROOT / 'data/basalt' / model), type='bind'),
                  Mount('/state/config.json', str(ROOT / os.environ['BASALT_CONFIG_DIR'] / CONFIGS[model]), type='bind', read_only=True),
                  Mount('/models', str(ROOT / 'models/llm/basalt'), type='bind', read_only=True)]
        check = ['CMD-SHELL', 'curl -fsS http://127.0.0.1:18081/health | grep -Eq \'"loaded"[[:space:]]*:[[:space:]]*true\'']
    name = 'idleforge-inference-qwen4' if model == 'qwen4' else 'idleforge-inference'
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
            warm.evict()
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
    # Only a graceful proxy shutdown after draining requests can park a model.
    if ready and model == 'qwen4' and conn.recv(1) == b'P' and any(v > 0 for v in BUDGETS.values()):
        warm.park(backend)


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
    parked_marker.unlink(missing_ok=True)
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
    with socket.socket(socket.AF_UNIX) as server, socket.socket(socket.AF_UNIX) as evict:
        path = endpoint.with_name('evict-qwen4')
        path.unlink(missing_ok=True)
        evict.bind(str(path))
        path.chmod(0o666)
        evict.listen(4)
        server.bind(str(endpoint))
        endpoint.chmod(0o666)
        server.listen(4)
        warm.listener = evict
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
            warm.evict()


if __name__ == '__main__':
    main()
