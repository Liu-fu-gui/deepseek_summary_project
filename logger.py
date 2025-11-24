# logger.py
import logging
import sys

class SafeFormatter(logging.Formatter):
    def format(self, record):
        if not hasattr(record, "task_id"):
            record.task_id = "-"
        return super().format(record)

def get_logger(name="app", level=logging.INFO):
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if not logger.handlers:
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(level)
        formatter = SafeFormatter(
            "[{asctime}][{levelname}][task_id={task_id}] {message}",
            style="{",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    
    logger.propagate = False
    return logger

logger = get_logger()

# 封装函数，保持旧接口
def log_info(msg, task_id="-"):
    logger.info(msg, extra={"task_id": task_id})

def log_error(msg, task_id="-"):
    logger.error(msg, extra={"task_id": task_id})