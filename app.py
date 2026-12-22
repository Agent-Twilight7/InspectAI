"""Gradio demo. Uses the same InspectionService as the REST API.

Run:  python app.py      (then open http://127.0.0.1:7860)
Env:  INSPECTAI_DEMO_HOST (default 127.0.0.1), INSPECTAI_DEMO_PORT (default 7860)
"""

from __future__ import annotations

import os

import gradio as gr
from PIL import Image

from src.api.service import InspectionService
from src.utils.config import load_config, resolve_path
from src.utils.logging import setup_logging

LABELS = {"ResNet-18 (CNN)": "resnet18", "DINOv2 ViT-S/14 (ViT)": "dinov2_small"}


def example_images() -> list[list[str]]:
    """A few test images per type, if the dataset is present locally."""
    cfg = load_config()
    test_dir = resolve_path(cfg["data"]["root"]) / cfg["data"]["category"] / "test"
    if not test_dir.is_dir():
        return []
    picks = []
    for type_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        picks += [[str(p)] for p in sorted(type_dir.glob("*.png"))[:1]]
    return picks


def build_demo(service: InspectionService) -> gr.Blocks:
    choices = [label for label, name in LABELS.items() if name in service.backbones]

    def inspect(image: Image.Image | None, model_label: str):
        if image is None:
            raise gr.Error("Upload an image first.")
        if model_label not in LABELS or LABELS[model_label] not in service.backbones:
            raise gr.Error("Selected model is not loaded.")
        result = service.predict(image, LABELS[model_label])
        verdict = "ANOMALOUS" if result.is_anomalous else "NORMAL"
        report = (f"### Decision: **{verdict}**\n\n"
                  f"| | |\n|---|---|\n"
                  f"| Anomaly score | `{result.score:.4f}` |\n"
                  f"| Threshold (p{service.detectors[result.backbone].image_percentile:g} of normal validation) "
                  f"| `{result.threshold:.4f}` |\n"
                  f"| Inference latency | `{result.latency_ms:.1f} ms` |\n"
                  f"| Feature extraction / NN search | `{result.timings_ms['feature_extraction']:.1f}` / "
                  f"`{result.timings_ms['nn_search']:.1f} ms` |")
        return image, result.heatmap_rgb, result.overlay_rgb, report

    with gr.Blocks(title="InspectAI") as demo:
        gr.Markdown("# InspectAI: industrial visual anomaly detection\n"
                    "Nearest-neighbour patch matching against a memory bank of defect-free images. "
                    f"Category: **{service.describe()[0]['category'] if service.backbones else 'n/a'}**. "
                    "Heatmap colours: blue = typical of normal images, red = far from anything normal.")
        with gr.Row():
            with gr.Column(scale=1):
                upload = gr.Image(type="pil", label="Upload image")
                model = gr.Radio(choices, value=choices[-1] if choices else None, label="Backbone")
                run = gr.Button("Inspect", variant="primary")
                examples = example_images()
                if examples:
                    gr.Examples(examples, inputs=[upload], label="MVTec AD test images")
            with gr.Column(scale=2):
                report = gr.Markdown()
                with gr.Row():
                    original = gr.Image(label="Original")
                    heatmap = gr.Image(label="Anomaly heatmap")
                    overlay = gr.Image(label="Overlay")
        run.click(inspect, inputs=[upload, model], outputs=[original, heatmap, overlay, report])
    return demo


if __name__ == "__main__":
    setup_logging()
    demo = build_demo(InspectionService.from_config())
    demo.launch(server_name=os.environ.get("INSPECTAI_DEMO_HOST", "127.0.0.1"),
                server_port=int(os.environ.get("INSPECTAI_DEMO_PORT", "7860")))
