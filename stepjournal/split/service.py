import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from ..json_codec import decode, encode
from .exceptions import BatchConflict, BatchError, UnknownBatch, UnknownModel
from .registry import ModelRegistry
from .store import SplitPredictionService

_ROUTES = (
    ('POST', '/models', 'register_model'),
    ('GET', '/models', 'list_models'),
    ('POST', '/batches', 'create_batch'),
    ('GET', '/batches', 'list_batches'),
    ('GET', '/batch', 'batch_info'),
    ('POST', '/submit', 'submit'),
    ('POST', '/close', 'close_batch'),
    ('GET', '/result', 'get_result'),
    ('GET', '/results', 'list_results'),
    ('GET', '/conflicts', 'conflicts'),
)
_STATUS = {BatchConflict: 409, BatchError: 400, UnknownBatch: 404, UnknownModel: 404}


class SplitPredictionServer:
    """Threading HTTP wrapper around :class:`SplitPredictionService`."""

    def __init__(self, host, port, service):
        self.host, self.port = host, port
        self.service = service

        outer = self

        class Handler(BaseHTTPRequestHandler):
            server_version = 'SplitPrediction/1.0'

            def log_message(self, *args):
                return

            def _send(self, status, body):
                data = encode(body)
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _body(self):
                length = int(self.headers.get('Content-Length', 0))
                if length <= 0:
                    raise BatchError('request requires a JSON body')
                try:
                    return decode(self.rfile.read(length))
                except (ValueError, UnicodeDecodeError) as error:
                    raise BatchError(f'invalid JSON body: {error}') from error

            def _dispatch(self, method, path, query):
                for route_method, route_path, handler_name in _ROUTES:
                    if method == route_method and path == route_path:
                        return getattr(self, handler_name)(query)
                self._send(404, {'error': 'unknown route', 'path': path})

            def do_GET(self):
                self._handle('GET')

            def do_POST(self):
                self._handle('POST')

            def _handle(self, method):
                parsed = urlparse(self.path)
                try:
                    self._dispatch(method, parsed.path, _query(parsed.query))
                except tuple(_STATUS) as error:
                    status = next(_STATUS[kind] for kind in type(error).__mro__ if kind in _STATUS)
                    self._send(status, {'error': str(error), 'type': type(error).__name__})
                except (TypeError, KeyError, ValueError) as error:
                    self._send(400, {'error': str(error), 'type': type(error).__name__})

            # ---------------------------------------------------------- routes

            def register_model(self, _query):
                body = self._body()
                model_id = outer.service.registry.register(body['weights'], body['bias'])
                self._send(201, {'model_id': model_id})

            def list_models(self, _query):
                self._send(200, {'models': outer.service.registry.list_models()})

            def create_batch(self, _query):
                body = self._body()
                info = outer.service.create_batch(
                    body['model_id'], batch_id=body.get('batch_id'), owners=body.get('owners'),
                    observations=body.get('observations'))
                self._send(201, info)

            def list_batches(self, _query):
                self._send(200, {'batches': outer.service.list_batches()})

            def batch_info(self, query):
                self._send(200, outer.service.batch_info(_required(query, 'batch_id')))

            def submit(self, _query):
                body = self._body()
                receipt = outer.service.submit(
                    _required(body, 'batch_id'), _required(body, 'endpoint_id'),
                    _required(body, 'observation_id'), _required(body, 'payload'))
                self._send(200, receipt)

            def close_batch(self, _query):
                body = self._body()
                self._send(200, outer.service.close_batch(_required(body, 'batch_id')))

            def get_result(self, query):
                self._send(200, outer.service.get_result(
                    _required(query, 'batch_id'), _required(query, 'observation_id')))

            def list_results(self, query):
                self._send(200, {'results': outer.service.list_results(_required(query, 'batch_id'))})

            def conflicts(self, query):
                self._send(200, {'conflicts': outer.service.conflicts(
                    _required(query, 'batch_id'), query.get('observation_id'))})

        self._handler = Handler
        self._httpd = None
        self._thread = None

    def serve_forever(self):
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._handler)
        self._httpd.serve_forever()

    def start(self):
        self._httpd = ThreadingHTTPServer((self.host, self.port), self._handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self._httpd.server_address[1]

    def stop(self):
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    @classmethod
    def open(cls, path, host='127.0.0.1', port=0):
        registry = ModelRegistry(str(path) + '.models.sqlite3')
        service = SplitPredictionService(path, registry=registry)
        return cls(host, port, service)


def _query(text):
    if not text:
        return {}
    values = (pair.split('=', 1) for pair in text.split('&') if pair)
    return {key: _unquote(value) for key, value in values}


def _unquote(value):
    from urllib.parse import unquote
    return unquote(value)


def _required(mapping, key):
    if not isinstance(mapping, dict) or key not in mapping or mapping[key] in (None, ''):
        raise BatchError(f'missing required field: {key}')
    return mapping[key]


class RemoteSplitService:
    """JSON/HTTP client mirroring the in-process service surface."""

    def __init__(self, base_url):
        self.base_url = base_url.rstrip('/')

    def _request(self, method, path, body=None, query=None):
        from urllib import error, request
        url = self.base_url + path
        if query:
            from urllib.parse import urlencode
            url += '?' + urlencode(query)
        data = encode(body) if body is not None else None
        req = request.Request(url, data=data, method=method,
                              headers={'Content-Type': 'application/json'})
        try:
            with request.urlopen(req, timeout=30) as response:
                return decode(response.read())
        except error.HTTPError as exc:
            detail = decode(exc.read())
            error_type = detail.get('type', 'BatchError')
            cls = next((kind for kind in (BatchConflict, UnknownBatch, UnknownModel, BatchError)
                        if kind.__name__ == error_type), BatchError)
            raise cls(detail.get('error', 'request failed')) from exc

    def register_model(self, weights, bias):
        return self._request('POST', '/models', {'weights': list(weights), 'bias': bias})['model_id']

    def create_batch(self, model_id, **options):
        return self._request('POST', '/batches', {'model_id': model_id, **options})

    def submit(self, batch_id, endpoint_id, observation_id, payload):
        return self._request('POST', '/submit',
                             {'batch_id': batch_id, 'endpoint_id': endpoint_id,
                              'observation_id': observation_id, 'payload': payload})

    def close_batch(self, batch_id):
        return self._request('POST', '/close', {'batch_id': batch_id})

    def get_result(self, batch_id, observation_id):
        return self._request('GET', '/result',
                             query={'batch_id': batch_id, 'observation_id': observation_id})

    def list_results(self, batch_id):
        return self._request('GET', '/results', query={'batch_id': batch_id})['results']

    def batch_info(self, batch_id):
        return self._request('GET', '/batch', query={'batch_id': batch_id})

    def list_batches(self):
        return self._request('GET', '/batches')['batches']

    def conflicts(self, batch_id, observation_id=None):
        query = {'batch_id': batch_id}
        if observation_id is not None:
            query['observation_id'] = observation_id
        return self._request('GET', '/conflicts', query=query)['conflicts']
