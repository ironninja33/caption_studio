import sys

from PyQt6.QtWidgets import QApplication

from src.models.settings import AppSettings
from src.views.main_window import MainWindow
from src.controllers.app_controller import AppController


def run():
    app = QApplication(sys.argv)

    # Initialize settings singleton
    settings = AppSettings.instance()
    settings.load()

    # Create the main window and wire everything via the top-level controller
    window = MainWindow()
    controller = AppController(window)  # noqa: F841  (prevent GC)

    window.show()
    sys.exit(app.exec())
