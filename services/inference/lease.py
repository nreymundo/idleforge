import os
import select
import socket
import sys

port = {'comfyui_auto': 18188, 'audiocpp_auto': 18189}.get(sys.argv[1], 18081)


def gaming_response():
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Denied(BaseHTTPRequestHandler):
        timeout = 5

        def respond(self):
            # llama-swap probes once before forwarding the triggering request.
            if self.server.probing and self.command == 'GET' and self.path in ('/health', '/system_stats'):
                self.server.probing = False
                self.send_response(200)
                self.end_headers()
                return
            self.server.timeout = 1
            self.send_response(503)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Retry-After', '30')
            self.end_headers()
            self.wfile.write(b'{"error":{"code":"gaming_active","message":"GPU inference is paused while Wine or Proton is running. Close the game and retry."}}')

        do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = respond

    # Allow concurrent requests to finish before llama-swap reaps the child.
    with HTTPServer(('127.0.0.1', int(sys.argv[2])), Denied) as server:
        server.probing = True
        server.timeout = 10
        while select.select([server], [], [], server.timeout)[0]:
            server.handle_request()


with socket.socket(socket.AF_UNIX) as lease:
    lease.connect('/control/lease')
    lease.sendall(sys.argv[1].encode() + b'\n')
    status = lease.recv(1)
    if status == b'G':
        gaming_response()
        sys.exit(0)
    if status != b'1':
        sys.exit('Backend unavailable; see manager logs')
    os.set_inheritable(lease.fileno(), True)
    os.environ['LEASE_MODEL'] = sys.argv[1]
    os.execl('/gpu-proxy', 'gpu-proxy', str(lease.fileno()), str(int(sys.argv[2])), str(port))
