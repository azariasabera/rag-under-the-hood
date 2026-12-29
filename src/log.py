"""
Sets up logging, so we can see what the program is doing and when.

The setup in this project is:
- print for the result I asked for (the hits, the statistics)
- logging for what happens on the way (loading, downloading, saving)
"""

import logging


def get_logger(name: str) -> logging.Logger:
    """Return a logger that shows messages like: [16:18:02] load.py: loaded 1106 chunks"""
    logger = logging.getLogger(name)
    if not logger.handlers:  # otherwise a second call would print every message twice
        handler = logging.StreamHandler()  # where messages go: the terminal
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(filename)s: %(message)s", datefmt="%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False  # don't pass messages on to the main logger, it could print them again
    return logger
