"""Windows entry point for the auction advisor."""

from multiprocessing import freeze_support


if __name__ == "__main__":
    freeze_support()
    from auction_advisor.app import main

    raise SystemExit(main())
