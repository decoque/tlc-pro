"""Allow `python -m tlc.backtest` and `python -m tlc`."""

from tlc.backtest import main

if __name__ == "__main__":
    raise SystemExit(main())
