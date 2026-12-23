"""Run the offline demonstration with python -m marketlab."""
import json
from .demo import run
if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
