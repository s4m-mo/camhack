from . import avg
from . import blink

PROCESSORS = {
    "average": avg.process,
    "blink": blink.process
}
