from .algaeNet import build

def build_model(args, num_cls=1000, training=False):
    return build(args, num_cls=num_cls, training=training)