from generation_studio.h3_turbo import BASE_MODEL_FILENAME
from tests.h3_contract.h3_graph_fixtures import h3_native_t2va_graph as _native


def h3_native_t2va_graph():
    graph = _native()
    graph["1"]["inputs"]["unet_name"] = BASE_MODEL_FILENAME
    return graph
