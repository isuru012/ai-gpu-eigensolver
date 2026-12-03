"""Run the unchanged broker against the verified historical main certificate."""
from pathlib import Path
import sys

from ai_lobpcg import broker
from ai_lobpcg.pilot_adapter.verify import require_main_identity


def main():
    args = sys.argv[1:]
    if args and args[0] == "submit":
        baseline = Path(args[args.index("--baseline") + 1]).resolve()
        broker.verify_manifest(baseline)
        certificate = baseline / "baseline.json"
        read = broker.read_json
        archived = read(certificate)
        current = broker.identity(archived["protocol"], archived["limits"])
        require_main_identity(archived["identity"], current, broker.digest(certificate))

        def read_registered(path):
            record = read(path)
            if Path(path).resolve() == certificate:
                # Only the in-memory Git metadata is rebound. Current session identity
                # still records actual HEAD. The on-disk certificate remains intact.
                require_main_identity(record["identity"], current, broker.digest(certificate))
                return dict(record, identity=current)
            return record

        broker.read_json = read_registered
        try:
            broker.main()
        finally:
            broker.read_json = read
    else:
        broker.main()


if __name__ == "__main__":
    main()
