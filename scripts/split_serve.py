import argparse
import sys

from stepjournal.split.service import SplitPredictionServer


def main(argv=None):
    parser = argparse.ArgumentParser(description='Run the split-endpoint prediction HTTP service')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--database', required=True, help='SQLite path for durable batch state')
    args = parser.parse_args(argv)
    server = SplitPredictionServer.open(args.database, host=args.host, port=args.port)
    print(f'split prediction service listening on {args.host}:{args.port} using {args.database}',
          file=sys.stderr)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.stop()


if __name__ == '__main__':
    main()
