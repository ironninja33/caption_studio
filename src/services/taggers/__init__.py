# Import each concrete backend so it registers itself with TaggerBackend
# via __init_subclass__.
from src.services.taggers.base import TaggerBackend  # noqa: F401
from src.services.taggers.wd_eva02 import WdEva02Backend  # noqa: F401
from src.services.taggers.pixai import PixaiBackend  # noqa: F401
from src.services.taggers.taggerine import TaggerineBackend  # noqa: F401
