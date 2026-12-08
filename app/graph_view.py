"""Standalone graph export for callers that request an HTML file."""
from html import escape

from pyvis.network import Network


def render(nodes, edges):
    network = Network(height="96vh", width="100%", bgcolor="#fffdf9", font_color="#43392f", cdn_resources="in_line")
    for node in nodes:
        network.add_node(node["id"], label=str(node.get("label") or node["id"]),
                         shape="dot", color="#c79a7e", size=11)
    for edge in edges:
        if edge["source"] in network.node_map and edge["target"] in network.node_map:
            text = str(edge.get("type") or "").replace("<SEP>", "\n")
            network.add_edge(edge["source"], edge["target"], title=escape(text),
                             label=str(edge.get("keywords") or "")[:60], color="#bdae9d")
    return network.generate_html()
