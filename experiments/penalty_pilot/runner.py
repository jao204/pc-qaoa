"""Rerun the saved 20-COP, five-rule penalty pilot."""
import argparse
import hashlib
import json
from pathlib import Path
from experiments.runner import experiment_pool, experiment_task, output_lock
from experiments.circuit_resources.circuits import configure
from .storage import digest, write_json

HERE = Path(__file__).resolve().parent

def task(job):
    from .studies import run_b_instance
    instance, config, output, run_id, manifest_hash = job
    run_b_instance(instance, config, output, run_id, manifest_hash, lambda: False)
    return instance['id']

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--threads', type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1 or args.threads < 1:
        parser.error('workers and threads must be positive')
    if args.output.resolve().is_relative_to((HERE / 'results').resolve()):
        parser.error('choose a separate output directory')
    configure(args.threads)
    manifest = json.loads((HERE / 'inputs/manifest.json').read_text())
    config = json.loads((HERE / 'inputs/config.json').read_text())
    root = HERE.parents[1]
    source = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in [*sorted((root / 'core').glob('*.py')), *sorted(HERE.glob('*.py'))]}
    provenance = dict(config=config, manifest_hash=manifest['hash'], source=source,
                      workers=args.workers, threads=args.threads)
    run_id = digest(provenance)
    with output_lock(args.output):
        path = args.output / 'run.json'
        if path.exists() and json.loads(path.read_text())['identifier'] != run_id:
            raise ValueError('Run provenance mismatch')
        write_json(path, dict(identifier=run_id, **provenance))
        jobs = [(x, config, args.output, run_id, manifest['hash']) for x in manifest['instances']]
        with experiment_pool(args.workers, args.threads, len(jobs)) as pool:
            futures = [pool.submit(experiment_task, task, x) for x in jobs]
            for future in futures:
                print(future.result(), flush=True)

if __name__ == '__main__':
    main()
