from . import avg, blink

PROCESSORS = {
    "average": avg.process,
    "blink": blink.process,
    "graft": blink.process_graft,
}
