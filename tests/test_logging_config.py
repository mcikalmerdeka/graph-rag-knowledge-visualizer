import logging

from graphrag.logging_config import get_logger, setup_logger


def test_setup_logger_is_idempotent(tmp_path):
    log_file = tmp_path / "app.log"
    logger = setup_logger("test_graphrag", log_file=log_file)
    handler_count = len(logger.handlers)

    setup_logger("test_graphrag", log_file=log_file)

    assert len(logger.handlers) == handler_count
    assert handler_count >= 1
    assert logger.level == logging.INFO


def test_get_logger_returns_child_logger():
    assert get_logger("graph").name == "graphrag.graph"
