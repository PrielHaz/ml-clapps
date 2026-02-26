# File: utilities/logging_preferences.py

import logging


# A singeleton class to manage the logging preferences of the project
class LoggingManager:
    # * Choose the logging level for the project
    project_logger_level = logging.DEBUG

    project_logger_setted = False

    project_logger_name = "project_logger"
    project_logger_logging_format = "%(funcName)s:%(levelname)s$: %(message)s"

    @staticmethod
    def get_logger(logger_name=project_logger_name):
        if logger_name == LoggingManager.project_logger_name:
            return LoggingManager.get_project_logger()
        else:
            return logging.getLogger(logger_name)

    @staticmethod
    def get_project_logger():
        if not LoggingManager.project_logger_setted:
            LoggingManager.setup_project_logger(
                level=LoggingManager.project_logger_level,
                logging_format=LoggingManager.project_logger_logging_format,
                logger_name=LoggingManager.project_logger_name,
            )
        return LoggingManager.all_project_logger

    @staticmethod
    def setup_project_logger(level, logging_format, logger_name):

        # Set the level for this project only, dont touch other modules loggers
        # create the project logger
        LoggingManager.all_project_logger = logging.getLogger(logger_name)
        LoggingManager.set_project_logging_level(level)
        # Set the format for the log messages
        formatter = logging.Formatter(logging_format)
        # create a console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        # add the handler to the project logger
        LoggingManager.all_project_logger.addHandler(console_handler)
        LoggingManager.project_logger_setted = True

    @staticmethod
    def set_project_logging_level(level):
        # Set the level for this project only, dont touch other modules loggers
        LoggingManager.all_project_logger.setLevel(level)
