"""Weight-tied depth controls. Layer registration and checkpoint keys stay physical."""


def set_passes(adapter, producer=1, reader=1):
    if producer < 1 or reader < 1 or min(producer, reader) != 1:
        raise ValueError("repeat at most one stack, at least once")
    count = len(adapter.radii) // adapter.reader_passes
    adapter.radii = adapter.radii[:count] * reader
    adapter.producer_passes = producer
    adapter.reader_passes = reader


def inactive_readers(adapter):
    """Precisely identify unused local K/V projections on read-only Qwen layers."""
    seen = set()
    unused = set()
    layers = adapter.model.model.layers
    for i, source in enumerate(adapter.sources):
        if source in seen and not adapter.radii[i]:
            attn = layers[adapter.boundary + i].self_attn
            for kind in ("k_proj", "k_norm", "v_proj", "v_norm"):
                module = getattr(attn, kind, None)
                if module is not None:
                    unused.update(id(p) for p in module.parameters())
        seen.add(source)
    return {name for name, p in adapter.named_parameters() if id(p) in unused}
