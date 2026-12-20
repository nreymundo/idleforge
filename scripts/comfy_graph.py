def image_graph():
    nodes = {}

    def add(kind, **inputs):
        node_id = str(len(nodes) + 1)
        nodes[node_id] = {"class_type": kind, "inputs": inputs}
        return [node_id, 0]

    def finish(samples, vae, prefix):
        images = add("VAEDecode", samples=samples, vae=vae)
        add("SaveImage", images=images, filename_prefix=prefix)
        return nodes

    return add, finish
