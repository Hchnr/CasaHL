"""Run frozen evaluation shards on already-running simulator services."""
import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit


def read_services(path):
    """Load a service manifest in node-local slot order."""
    path = Path(path)
    entries = json.loads(path.read_text())
    if not isinstance(entries, list) or not entries:
        raise ValueError('services file must contain a nonempty array')
    slots, gpus, services = {}, set(), []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError('service entry must be an object')
        slot, gpu, port = entry.get('slot'), entry.get('gpu'), entry.get('port')
        url, token = entry.get('url'), entry.get('token_file')
        if (type(slot) is not int or slot < 0 or type(port) is not int or not 1 <= port <= 65535 or
                type(gpu) not in (int, str) or not str(gpu).isascii() or not str(gpu).isdigit() or
                not isinstance(url, str) or not url or not isinstance(token, str) or not token):
            raise ValueError('service entry has invalid slot, GPU, port, URL or token_file')
        gpu = int(gpu)
        if slot in slots or gpu in gpus:
            raise ValueError('services file has duplicate slot or GPU')
        parsed = urlsplit(url)
        if parsed.port != port:
            raise ValueError('service URL port does not match its port field')
        token_path = Path(token)
        if not token_path.is_absolute():
            token_path = path.parent / token_path
        slots[slot] = (url, str(token_path))
        gpus.add(gpu)
    if set(slots) != set(range(len(slots))):
        raise ValueError('service slots must be contiguous starting at zero')
    services.extend(slots[i] for i in range(len(slots)))
    return services


def build_workers(args):
    """Build argument vectors without shell interpretation or token contents."""
    workers = []
    for offset in range(args.local_shards):
        url, token_file = args.service[offset % len(args.service)]
        shard = args.first_shard + offset
        command = [sys.executable, '-m', 'casahl.batch_eval',
                   '--sdk-zip', str(args.sdk_zip), '--cases', str(args.cases),
                   '--baseline-cases', str(args.baseline_cases), '--env-url', url,
                   '--token-file', str(token_file), '--output', str(args.output),
                   '--num-shards', str(args.num_shards), '--shard-index', str(shard),
                   '--max-control-steps', str(args.max_control_steps)]
        for case in args.case:
            command.extend(['--case', case])
        for enabled, flag in ((args.resume, '--resume'),
                              (args.record_video, '--record-video'),
                              (args.include_development_cases, '--include-development-cases'),
                              (args.dry_run, '--dry-run')):
            if enabled:
                command.append(flag)
        workers.append((shard, command))
    return workers


def run_workers(workers, output):
    """Wait for every worker, preserving per-shard logs and exit statuses."""
    log_root = Path(output) / '_launcher'
    log_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix='run-', dir=log_root))
    processes = []
    stopping = False

    def request_stop(_signum, _frame):
        # Finish registering any subprocess being spawned before tearing down.
        nonlocal stopping
        stopping = True

    previous = signal.signal(signal.SIGTERM, request_stop)
    # Keep OpenCV and BLAS from creating a host-sized thread pool per shard.
    environment = dict(os.environ, OPENCV_FOR_THREADS_NUM='1', OPENBLAS_NUM_THREADS='1',
                       OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    try:
        for shard, command in workers:
            if stopping:
                raise SystemExit(128 + signal.SIGTERM)
            log = (run_dir / f'shard-{shard:04d}.log').open('x')
            try:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
            except BaseException:
                log.close()
                raise
            processes.append((shard, process, log))
        results = []
        for shard, process, log in processes:
            while not stopping:
                try:
                    code = process.wait(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    continue
            if stopping:
                raise SystemExit(128 + signal.SIGTERM)
            log.close()
            results.append({'shard': shard, 'exit_code': code,
                            'log': f'shard-{shard:04d}.log'})
    except BaseException:
        for _, process, _ in processes:
            if process.poll() is None:
                process.terminate()
        for _, process, log in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            log.close()
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)
    summary = {'workers': results, 'failed_shards': [r['shard'] for r in results if r['exit_code'] != 0]}
    (run_dir / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return run_dir, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdk-zip', type=Path, required=True)
    parser.add_argument('--cases', type=Path, required=True, help='frozen case manifest')
    parser.add_argument('--baseline-cases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='shared results directory')
    parser.add_argument('--num-shards', type=int, required=True, help='total across all nodes')
    parser.add_argument('--first-shard', type=int, required=True, help='first shard index on this node')
    parser.add_argument('--workers-per-service', type=int, default=1,
                        help='maximum concurrent workers for each service (default: 1)')
    parser.add_argument('--local-shards', type=int,
                        help='number of consecutive shards on this node (default: available capacity or remaining shards)')
    services = parser.add_mutually_exclusive_group(required=True)
    services.add_argument('--service', action='append', nargs=2, metavar=('URL', 'TOKEN_FILE'),
                          help='existing simulator endpoint and token file; repeat once per service')
    services.add_argument('--services-file', type=Path, help='node-local simulator services JSON')
    parser.add_argument('--case', action='append', default=[])
    parser.add_argument('--max-control-steps', type=int, default=0)
    parser.add_argument('--include-development-cases', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--record-video', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if args.services_file:
        try:
            args.service = read_services(args.services_file)
        except (OSError, ValueError) as exc:
            parser.error(f'invalid services file: {exc}')
    if (args.num_shards < 1 or not 0 <= args.first_shard < args.num_shards or
            args.max_control_steps < 0 or args.workers_per_service < 1):
        parser.error('invalid shard range, workers-per-service or max-control-steps')
    capacity = len(args.service) * args.workers_per_service
    if args.local_shards is None:
        args.local_shards = min(capacity, args.num_shards - args.first_shard)
    if (args.local_shards < 1 or args.local_shards > capacity or
            args.first_shard + args.local_shards > args.num_shards):
        parser.error('local-shards exceeds service capacity or global shard range')
    endpoints = []
    urls = [url for url, _ in args.service]
    for url in urls:
        parsed = urlsplit(url)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            parser.error('service URLs must be HTTP(S) URLs without credentials, query or fragment')
        try:
            port = parsed.port or (443 if parsed.scheme == 'https' else 80)
        except ValueError:
            parser.error('service URL has invalid port')
        endpoints.append((parsed.scheme, parsed.hostname.lower(), port, parsed.path.rstrip('/')))
    if len(set(endpoints)) != len(endpoints):
        parser.error('each service needs a distinct simulator service URL; use --workers-per-service for concurrency')
    for path in (args.sdk_zip, args.cases):
        if not path.is_file():
            parser.error(f'file does not exist: {path}')
    if not args.baseline_cases.is_dir():
        parser.error(f'baseline directory does not exist: {args.baseline_cases}')
    if not args.dry_run:
        for _, token in args.service:
            if not Path(token).is_file():
                parser.error(f'token file does not exist: {token}')
    run_dir, summary = run_workers(build_workers(args), args.output)
    print(json.dumps({'log_directory': str(run_dir), 'first_shard': args.first_shard,
                      'local_shards': args.local_shards, 'num_shards': args.num_shards,
                      'workers_per_service': args.workers_per_service, **summary}), flush=True)
    if summary['failed_shards']:
        raise SystemExit('one or more shards failed; inspect their logs and retry with --resume')


if __name__ == '__main__':
    main()
