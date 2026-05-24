import sys

from PyQt6.QtWidgets import QApplication

from src.models.settings import AppSettings
from src.db.engine import init_engine
from src.db.bootstrap import init_schema
from src.views.main_window import MainWindow
from src.controllers.app_controller import AppController


def run():
    app = QApplication(sys.argv)

    # Initialize settings singleton
    settings = AppSettings.instance()
    settings.load()

    # Initialize the database. init_engine is idempotent and uses the path
    # from AppSettings.CONFIG_DIR / app.db (or $IMAGE_PREPROCESSING_DB_PATH).
    engine = init_engine()
    init_schema(engine)

    # Create the main window and wire everything via the top-level controller
    window = MainWindow()
    controller = AppController(window)  # noqa: F841  (prevent GC)

    window.show()
    sys.exit(app.exec())
