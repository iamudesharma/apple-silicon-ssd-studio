"""Exercise the LAN handler on ephemeral loopback sockets without a real key or weights."""
from base64 import b64encode
from contextlib import ExitStack, redirect_stderr
from io import StringIO
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Interface
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import media_server as studio
import qwen_api
import switch

KEY = 'a5' * 32
BEARER = 'Bearer ' + KEY
BASIC = 'Basic ' + b64encode(('studio:' + KEY).encode()).decode()
JOB = 'b' * 32
PATH = '/v1/jobs/' + JOB


class Startup(unittest.TestCase):
    def test_local_does_not_request_network_or_key(self):
        flags, rest = studio.network_options(['--port','19800','--local'])
        self.assertEqual(rest,['--port','19800'])
        with ExitStack() as stack, patch.object(studio,'ThreadingHTTPServer'), \
                patch.object(qwen_api,'wifi_interface') as detect, patch.object(qwen_api,'api_key') as key:
            self.assertEqual(len(studio.listeners(stack,flags,19800)),1)
            detect.assert_not_called()
            key.assert_not_called()

    def test_auto_or_strict_network_without_private_address(self):
        with ExitStack() as stack, patch.object(studio,'ThreadingHTTPServer'), \
                patch.object(qwen_api,'wifi_interface',side_effect=ValueError('no address')), \
                patch.object(qwen_api,'api_key') as key, redirect_stderr(StringIO()) as err:
            self.assertEqual(len(studio.listeners(stack,studio.network_options([])[0],8080)),1)
            self.assertIn('Mac only',err.getvalue())
            with self.assertRaisesRegex(ValueError,'no address'):
                studio.listeners(stack,studio.network_options(['--wifi'])[0],8080)
            key.assert_not_called()

    def test_auto_network_uses_specific_private_ip_and_private_key(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack, \
                patch.object(studio,'ThreadingHTTPServer') as local, \
                patch.object(qwen_api, 'KEY_FILE', Path(tmp)/'private'/'wifi.key'), \
                patch.object(qwen_api.subprocess,'check_output',side_effect=[
                    'Hardware Port: Wi-Fi\nDevice: en0\n',
                    '  inet 192.168.0.13 netmask 0xffffff00\n  status: active']), \
                patch.object(qwen_api,'WifiServer') as lan:
            servers=studio.listeners(stack,studio.network_options([])[0],8080)
            self.assertEqual(len(servers),2)
            local.assert_called_once_with(('127.0.0.1',8080),studio.Studio)
            lan.assert_called_once_with(IPv4Interface('192.168.0.13/24'),8080,
                                        qwen_api.api_key(),handler=studio.WifiStudio)
            self.assertEqual(qwen_api.KEY_FILE.stat().st_mode & 0o777,0o600)
            qwen_api.KEY_FILE.chmod(0o644)
            with self.assertRaisesRegex(ValueError,'private key'):
                qwen_api.api_key(create=True)

    def test_public_or_disconnected_network_never_binds(self):
        for ip,state in [('198.51.100.1','active'),('10.1.2.3','inactive')]:
            with patch.object(qwen_api.subprocess,'check_output',side_effect=[
                    'Hardware Port: Wi-Fi\nDevice: en0\n',
                    f'  inet {ip} netmask 0xffffff00\n  status: {state}']), self.assertRaises(ValueError):
                qwen_api.wifi_interface()

    def test_installed_specialist_preserves_auto_and_can_be_hidden(self):
        with patch.dict(studio.MODELS,vectorize=['vtracer']), patch.object(studio,'check_assets'), \
                patch.object(Path,'is_dir',return_value=True),patch.dict(os.environ,STUDIO_ANIONEX='0'):
            studio.installed_models()
            self.assertEqual(studio.MODELS['vectorize'],['vtracer'])
            os.environ.pop('STUDIO_ANIONEX')
            studio.installed_models()
            self.assertEqual(studio.MODELS['vectorize'],['vtracer',studio.ANIONEX_ID])


class ChatFixture(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        p = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.seen.append((self.path, p['model'], self.headers.get('Authorization')))
        stream = p.get('stream')
        body = b'data: {"choices":[]}\n\ndata: [DONE]\n\n' if stream else b'{"tokens":1}'
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream' if stream else 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@unittest.skipUnless(os.getenv('Q4_TEST_OPENCODE_MOCK') == '1', 'opt-in loopback HTTP')
class StudioWifi(unittest.TestCase):
    def serve(self, server):
        thread = threading.Thread(target=server.serve_forever, args=(.01,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

    def setUp(self):
        self.enterContext(patch.dict(studio.MODELS, vectorize=['vtracer', studio.ANIONEX_ID]))
        self.worker = self.enterContext(patch.object(switch, 'Worker'))
        self.server = qwen_api.WifiServer(IPv4Interface('127.0.0.1/8'), 0, KEY,
                                          handler=studio.WifiStudio)
        self.host = f'127.0.0.1:{self.server.server_port}'
        self.origin = 'http://' + self.host
        self.server.switch = switch.Switch(16384, 'balanced')
        self.server.upload = threading.Lock()
        self.jobs = self.server.jobs = Mock()
        self.jobs.submit.return_value = dict(id=JOB, status='queued')
        self.jobs.snapshot.return_value = dict(id=JOB, status='completed', kind='video',
                                               files=dict.fromkeys(studio.FILES))
        self.serve(self.server)

    def request(self, path, body=None, *, auth=BEARER, headers=None):
        fields = {'Authorization': auth} if auth else {}
        fields.update(headers or {})
        if body is not None:
            fields['Content-Type'] = 'application/json'
        client = HTTPConnection('127.0.0.1', self.server.server_port, timeout=4)
        try:
            if body is None:
                client.request('GET', path, headers=fields)
            else:
                client.request('POST', path, json.dumps(body), fields)
            with client.getresponse() as response:
                return response.status, response.read(), response.headers
        finally:
            client.close()

    def test_authentication_precedes_dispatch(self):
        self.assertFalse(self.server.verify_request(None, ('192.168.1.9', 1234)))
        for path, body in [('/v1/models', None), (switch.CHAT, {}), (switch.COUNT, {}),
                           (PATH, None), (PATH+'/result?format=svg', None), (PATH+'/cancel', {}),
                           *[(route, {}) for route in studio.TASKS]]:
            with self.subTest(path=path):
                self.assertEqual(self.request(path, body, auth=None)[0], 401)
        for auth in ['Bearer wrong', 'Bearer local', 'Basic ???']:
            self.assertEqual(self.request('/v1/models', auth=auth)[0], 401)
        self.assertEqual(self.request('/v1/models', headers={'authorization': BEARER})[0], 401)
        for headers in [{'Host': 'localhost'}, {'Origin': 'http://other.invalid'},
                        {'Host': self.host, 'host': self.host},
                        {'Origin': self.origin, 'origin': self.origin}]:
            self.assertEqual(self.request('/v1/models', headers=headers)[0], 403)
        for path in ['/health', '/status', self.origin + PATH, PATH + '/result?format=mp4&format=svg']:
            self.assertIn(self.request(path)[0], (400, 403, 404))
        self.assertFalse(self.jobs.mock_calls)
        self.worker.assert_not_called()

    def test_browser_challenge_and_origin_for_mutations(self):
        status, _, headers = self.request('/', auth=None)
        self.assertEqual(status, 401)
        self.assertIn('Basic', headers['WWW-Authenticate'])
        for path in studio.STATIC:
            status, data, _ = self.request(path, auth=BASIC)
            self.assertEqual(status, 200)
            self.assertNotIn(KEY.encode(), data)
        for headers in ({}, {'Origin': 'http://other.invalid'}):
            self.assertIn(self.request(PATH+'/cancel', {}, auth=BASIC, headers=headers)[0], (401, 403))
        self.jobs.snapshot.assert_not_called()
        self.assertEqual(self.request(PATH+'/cancel', {}, auth=BASIC, headers={'Origin': self.origin})[0], 200)
        self.jobs.snapshot.assert_called_once_with(JOB, cancel=True)

    def test_model_discovery_chat_stream_and_count(self):
        status, body, _ = self.request('/v1/models')
        self.assertEqual(status, 200)
        models = {m['id']: m['capabilities'] for m in json.loads(body)['data']}
        endpoints = {m['id']: m['endpoints'] for m in json.loads(body)['data']}
        self.assertEqual(endpoints['inkling-2-mini'],[switch.CHAT,switch.COUNT])
        self.assertIn('/v1/svg/generations',endpoints['qwen4-35b-a3b'])
        for path,kind in studio.TASKS.items():
            for model in studio.MODELS[kind]:
                self.assertIn(path,endpoints[model])
        for kind, names in studio.MODELS.items():
            for name in names:
                self.assertIn(kind, models[name])
        engine = ThreadingHTTPServer(('127.0.0.1', 0), ChatFixture)
        engine.seen = []
        self.serve(engine)
        def start(model, ctx, profile):
            worker = Mock(model=model, ctx=ctx, port=engine.server_port)
            worker.proc.poll.return_value = None
            return worker
        self.worker.side_effect = start
        for route, model in [(switch.CHAT, 'qwen4-35b-a3b'), (switch.COUNT, 'inkling-2-mini')]:
            self.assertIn('chat', models[model])
            payload = dict(model=model, messages=[dict(role='user', content='Hello')], stream=route==switch.CHAT)
            status, data, headers = self.request(route, payload)
            self.assertEqual(status, 200)
            self.assertEqual(engine.seen[-1], (route, model, None))
            if route == switch.CHAT:
                self.assertEqual(headers.get_content_type(), 'text/event-stream')
                self.assertTrue(data.endswith(b'data: [DONE]\n\n'))
            else:
                self.assertEqual(json.loads(data), {'tokens': 1})
        self.assertEqual(self.server.switch.starts, 2)

    def test_media_jobs_results_and_cancellation(self):
        params = {'video': {'prompt': 'Waves'}, 'generate': {'prompt': 'Sun'},
                  'vectorize': {'image': 'data:image/png;base64,AA=='},
                  'edit': {'svg': '<svg/>'}, 'preview': {'svg': '<svg/>'}}
        for route, kind in studio.TASKS.items():
            for model in studio.MODELS[kind]:
                body = dict(params[kind], model=model)
                status, data, _ = self.request(route, body)
                self.assertEqual(status, 202)
                self.assertEqual(json.loads(data)['id'], JOB)
                self.jobs.submit.assert_called_with(kind, body)
        self.assertEqual(self.request(PATH)[0], 200)
        self.jobs.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.jobs.root/JOB).mkdir()
        for fmt, (name, mime) in studio.FILES.items():
            (self.jobs.root/JOB/name).write_bytes(b'012345')
            route = PATH + '/result?format=' + fmt
            status, data, headers = self.request(route)
            self.assertEqual((status, data, headers.get_content_type()), (200, b'012345', mime))
        status, data, headers = self.request(PATH+'/result?format=mp4', auth=BASIC,
                                             headers={'Range': 'bytes=1-3'})
        self.assertEqual((status, data, headers['Content-Range']), (206, b'123', 'bytes 1-3/6'))
        self.assertEqual(self.request(PATH+'/cancel', {})[0], 200)
        self.jobs.snapshot.assert_called_with(JOB, cancel=True)

    def test_opencode_wifi_config_with_installed_client(self):
        from check_opencode import offline_env
        from test_opencode_stream import mock_provider
        config=Path(__file__).resolve().parents[1]/'examples'/'opencode.wifi.json'
        with tempfile.TemporaryDirectory() as tmp, mock_provider(False) as provider:
            work=Path(tmp).resolve()
            env=offline_env(work,config)
            env.update(STUDIO_BASE_URL=self.origin+'/v1', QWEN4_WIFI_KEY=KEY)
            def start(model,ctx,profile):
                worker=Mock(model=model,ctx=ctx,port=provider.server_port)
                worker.proc.poll.return_value=None
                return worker
            self.worker.side_effect=start
            for model in self.server.switch.contexts:
                provider.visible.set()
                provider.requests.clear()
                result=subprocess.run(['opencode','run','--pure','--title','LAN test','--model',
                                       'q4m1/'+model,'Say hello.'], env=env, cwd=work,
                                      stdin=subprocess.DEVNULL,capture_output=True,text=True,timeout=35)
                self.assertEqual(result.returncode,0,result.stderr[-500:])
                self.assertIn('Visible answer.',result.stdout)
                self.assertIn(model,[p['model'] for p in provider.requests])
