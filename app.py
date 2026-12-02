"""CleanTech's honest, model-aware Gradio demo."""

from pathlib import Path
from html import escape
import math

import gradio as gr
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "cleantech_efficientnetv2b2.keras"
IMAGE_SIZE = (124, 124)
CLASS_NAMES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
DATASET_COUNTS = {
    "cardboard": 403,
    "glass": 501,
    "metal": 410,
    "paper": 594,
    "plastic": 482,
    "trash": 137,
}
DATASET_TOTAL = sum(DATASET_COUNTS.values())


def load_classifier(model_path=MODEL_PATH):
    """Load a compatible, real Keras export; never substitute a demo model."""
    if not model_path.is_file():
        return None, "No trained model file is installed."

    try:
        import tensorflow as tf

        model = tf.keras.models.load_model(model_path, compile=False)
        input_shape = model.input_shape
        output_shape = model.output_shape
        if isinstance(input_shape, list) or isinstance(output_shape, list):
            raise ValueError("The export must have one input and one output.")
        if tuple(input_shape[1:]) != (124, 124, 3):
            raise ValueError("Expected one 124 × 124 RGB image as model input.")
        if output_shape[-1] != len(CLASS_NAMES):
            raise ValueError("Expected six output scores in the documented class order.")
        return model, "Trained model loaded."
    except Exception as exc:
        return None, f"The model export could not be loaded: {exc}"


def prepare_image(image):
    """Prepare a user image using the notebook's 124 × 124 RGB input size."""
    if image is None:
        raise ValueError("Choose an image before classifying.")
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))
    return np.asarray(image.convert("RGB").resize(IMAGE_SIZE), dtype=np.float32)


def classify_image(image, model):
    """Run inference only when a validated trained model is supplied."""
    if model is None:
        raise RuntimeError("Classification is unavailable until trained weights are installed.")

    batch = np.expand_dims(prepare_image(image), axis=0)
    scores = np.asarray(model.predict(batch, verbose=0))
    if scores.shape != (1, len(CLASS_NAMES)) or not np.isfinite(scores).all():
        raise ValueError("The model returned an invalid set of six class scores.")
    if not math.isclose(float(scores[0].sum()), 1.0, rel_tol=0.02, abs_tol=0.02):
        raise ValueError("The model output is not a six-class probability distribution.")
    return {name: float(score) for name, score in zip(CLASS_NAMES, scores[0])}


MODEL, MODEL_MESSAGE = load_classifier()
MODEL_READY = MODEL is not None


def build_category_strip():
    rows = []
    for name, count in DATASET_COUNTS.items():
        percentage = count / DATASET_TOTAL * 100
        rows.append(
            f"""
            <div class="category-row" role="listitem">
              <span class="category-name"><i class="material-mark mark-{name}" aria-hidden="true"></i>{name}</span>
              <span class="category-bar" aria-hidden="true"><i style="width:{percentage:.2f}%"></i></span>
              <span class="category-count">{count:,}</span>
            </div>"""
        )
    return "\n".join(rows)


def status_copy():
    if MODEL_READY:
        return (
            '<span class="status-dot ready" aria-hidden="true"></span>'
            '<span><strong>Model ready</strong><small>Real trained weights are loaded. You can try an image below.</small></span>'
        )
    return (
        '<span class="status-dot" aria-hidden="true"></span>'
        '<span><strong>Classifier not available</strong><small>No compatible trained weights are installed. '
        'Image classification is currently disabled.</small></span>'
    )


CSS = """
:root {
  --forest: #102a22; --deep: #1d4938; --leaf: #a6cf55; --paper: #f4f0e5;
  --ink: #1d2924; --stone: #5d695f; --orange: #d77a4a; --line: #d9d5c9;
}
* { box-sizing: border-box; }
body { background: var(--forest) !important; color: var(--ink); }
.gradio-container { max-width: 100% !important; padding: 0 !important; margin: 0 !important; }
.gradio-container > .main { padding: 0 !important; }
.cleantech-shell { width: 100%; overflow: hidden; background: var(--forest); }
.site-header { max-width: 1240px; margin: 0 auto; padding: 22px 40px; display:flex; align-items:center; justify-content:space-between; color:var(--paper); }
.brand { display:flex; align-items:center; gap:11px; color:var(--paper); text-decoration:none; font-weight:750; letter-spacing:-.04em; font-size:19px; }
.brand-mark { width:29px; height:29px; display:grid; place-items:center; background:var(--leaf); color:var(--forest); border-radius:50% 50% 50% 8px; font-size:14px; transform:rotate(-8deg); }
.brand-mark span { transform:rotate(8deg); }
.header-links { display:flex; gap:28px; align-items:center; }
.header-links a { color:#e4e6d9; text-decoration:none; font-size:12px; letter-spacing:.04em; }
.header-links a:hover { color:var(--leaf); }
.hero { position:relative; max-width:1240px; margin:0 auto; padding:55px 40px 72px; display:grid; grid-template-columns:1.04fr .96fr; gap:44px; align-items:center; color:var(--paper); }
.hero::before { content:""; position:absolute; width:560px; height:560px; right:-130px; top:-310px; border:1px solid rgba(244,240,229,.08); border-radius:50%; box-shadow:0 0 0 48px rgba(244,240,229,.025),0 0 0 96px rgba(244,240,229,.02); pointer-events:none; }
.eyebrow { color:var(--leaf); font-size:10px; text-transform:uppercase; letter-spacing:.19em; font-weight:750; display:flex; align-items:center; gap:10px; }
.eyebrow::before { content:""; width:21px; height:1px; background:var(--leaf); }
.hero h1 { font-family:Georgia,"Times New Roman",serif; font-weight:400; font-size:clamp(48px,6.3vw,82px); line-height:.98; letter-spacing:-.055em; margin:23px 0 20px; max-width:650px; }
.hero h1 em { color:var(--leaf); font-weight:400; }
.hero-copy { max-width:480px; color:#d5ddd1; font-size:15px; line-height:1.75; }
.hero-actions { display:flex; align-items:center; gap:20px; margin-top:27px; }
.hero-link { color:var(--forest); background:var(--leaf); padding:12px 17px; font-weight:750; font-size:12px; text-decoration:none; border-radius:2px; }
.hero-link:hover { background:#badb78; }
.hero-note { color:#bac7b8; font-size:11px; }
.orbit-stage { position:relative; height:365px; display:grid; place-items:center; }
.orbit { position:absolute; width:304px; height:304px; border:1px solid rgba(244,240,229,.28); border-radius:50%; transform:rotate(-24deg); }
.orbit::before,.orbit::after { content:""; position:absolute; border:1px solid rgba(166,207,85,.42); border-radius:50%; }
.orbit::before { inset:27px -19px; transform:rotate(57deg); }
.orbit::after { inset:68px -47px; transform:rotate(-38deg); }
.orbit-core { width:177px; height:177px; border-radius:50%; background:var(--leaf); display:grid; place-items:center; position:relative; box-shadow:0 16px 70px rgba(0,0,0,.2); }
.orbit-core::before { content:""; position:absolute; inset:12px; border:1px dashed rgba(16,42,34,.43); border-radius:50%; }
.core-symbol { width:71px; height:71px; border:2px solid var(--forest); border-radius:50%; display:grid; place-items:center; font-size:30px; color:var(--forest); }
.orbit-label { position:absolute; color:#dae1d4; font-size:9px; letter-spacing:.14em; text-transform:uppercase; }
.orbit-label.label-top { top:27px; right:22px; }.orbit-label.label-bottom { bottom:36px; left:5px; }
.orbit-tag { position:absolute; right:0; bottom:34px; padding:11px 14px; background:#1b3d30; color:var(--paper); border:1px solid rgba(244,240,229,.17); font-size:10px; letter-spacing:.1em; }
.status-wrap { background:var(--orange); color:#2f2118; }
.status-inner { max-width:1240px; padding:17px 40px; margin:auto; display:flex; gap:13px; align-items:center; }
.status-dot { flex:none; width:9px; height:9px; border-radius:50%; background:#65391f; box-shadow:0 0 0 4px rgba(101,57,31,.16); }
.status-dot.ready { background:#337443; box-shadow:0 0 0 4px rgba(51,116,67,.16); }
.status-inner strong { font-size:12px; display:block; letter-spacing:.02em; }
.status-inner small { display:block; font-size:11px; margin-top:2px; opacity:.88; }
.paper-section { background:var(--paper); padding:82px 40px; }
.section-inner { max-width:1160px; margin:0 auto; }
.section-kicker { color:#5c7d42; font-size:10px; text-transform:uppercase; letter-spacing:.18em; font-weight:800; }
.section-title { font-family:Georgia,"Times New Roman",serif; color:var(--ink); font-size:clamp(34px,4vw,51px); line-height:1.04; letter-spacing:-.045em; font-weight:400; margin:12px 0 14px; }
.section-intro { max-width:560px; color:#667067; font-size:13px; line-height:1.75; }
.demo-layout { max-width:1160px; margin:0 auto; display:grid !important; grid-template-columns:.84fr 1.16fr; gap:55px; align-items:start; background:var(--paper) !important; }
#demo { border:0 !important; border-radius:0 !important; background:var(--paper) !important; padding:82px 40px !important; }
#demo .demo-copy, #demo .demo-copy .wrap, #demo .demo-copy .html-container { background:var(--paper) !important; color:var(--ink) !important; }
#demo .demo-copy { align-self:start; min-height:0; height:auto; }
#demo .demo-copy .section-title { color:var(--ink) !important; }
#demo .demo-copy .section-intro { color:#536057 !important; }
#demo .demo-panel { background:#ebe7db; border:1px solid var(--line); padding:26px; }
.demo-panel h3 { margin:0 0 8px; font-family:Georgia,"Times New Roman",serif; font-size:23px; font-weight:400; }
.demo-panel p { margin:0; font-size:12px; color:#667067; line-height:1.65; }
.demo-help { margin-top:18px !important; padding-top:14px; border-top:1px solid var(--line); font-size:10px !important; }
.demo-status { margin-top:19px; padding:12px; background:#f6e5d9; border-left:3px solid var(--orange); color:#593a2a; font-size:11px; line-height:1.6; }
.demo-status.ready { background:#e2ebd5; border-color:#719746; color:#314a25; }
#image-input { margin-top:24px; }
#classify-button { margin-top:10px; background:var(--deep) !important; color:white !important; }
#classify-button:disabled { opacity:.48; }
#prediction-output { margin-top:15px; }
.dataset-section { background:#e9e5d8; padding:84px 40px 92px; }
.dataset-heading { display:flex; justify-content:space-between; align-items:end; gap:24px; margin-bottom:31px; }
.total-figure { color:var(--deep); text-align:right; font-size:10px; text-transform:uppercase; letter-spacing:.13em; }
.total-figure strong { display:block; font-family:Georgia,"Times New Roman",serif; font-size:37px; letter-spacing:-.04em; text-transform:none; line-height:1.15; }
.dataset-layout { display:grid; grid-template-columns:1.1fr .9fr; gap:53px; }
.dataset-list { border-top:1px solid #c9c6ba; }
.category-row { min-height:51px; display:grid; grid-template-columns:142px 1fr 54px; align-items:center; gap:15px; border-bottom:1px solid #cfccbf; }
.category-name { display:flex; align-items:center; gap:9px; color:#37443b; font-size:12px; text-transform:capitalize; }
.material-mark { width:9px; height:9px; background:#6b9371; display:inline-block; border-radius:1px; }
.mark-glass { background:#76a29b; border-radius:50% 50% 2px 2px; }.mark-metal { background:#87939a; border-radius:50%; }
.mark-paper { background:#c5a96c; }.mark-plastic { background:#85a94c; border-radius:3px; }.mark-trash { background:#a87960; transform:rotate(45deg); }
.category-bar { height:4px; background:#d8d4c8; display:block; overflow:hidden; }
.category-bar i { height:100%; display:block; background:var(--deep); }
.category-count { font-variant-numeric:tabular-nums; color:var(--ink); text-align:right; font-size:12px; font-weight:700; }
.dataset-caption { color:#71796e; font-size:10px; line-height:1.65; margin-top:13px; }
.dataset-aside { padding:24px 25px; background:var(--forest); color:var(--paper); position:relative; }
.dataset-aside::after { content:""; position:absolute; top:0; right:0; width:32px; height:32px; border-left:1px solid rgba(166,207,85,.3); border-bottom:1px solid rgba(166,207,85,.3); }
.dataset-aside h3 { color:var(--leaf); font-family:Georgia,"Times New Roman",serif; font-size:24px; font-weight:400; margin:0 0 22px; }
.flow-step { display:grid; grid-template-columns:30px 1fr; gap:12px; margin:18px 0; align-items:start; }
.flow-number { color:var(--leaf); font-size:10px; padding-top:3px; }
.flow-step strong { font-size:12px; font-weight:650; display:block; }
.flow-step small { display:block; color:#c2cec1; font-size:10px; line-height:1.55; margin-top:4px; }
.flow-rule { height:1px; margin-left:14px; width:1px; background:rgba(166,207,85,.6); }
.method-section { background:var(--paper); padding:82px 40px; }
.method-grid { display:grid; grid-template-columns:1fr 1fr; gap:60px; align-items:start; }
.method-facts { border-top:1px solid var(--line); }
.fact-row { display:grid; grid-template-columns:120px 1fr; gap:20px; border-bottom:1px solid var(--line); padding:15px 0; }
.fact-row span { color:#6b766b; font-size:10px; text-transform:uppercase; letter-spacing:.11em; }
.fact-row strong { color:#29362e; font-size:12px; font-weight:650; }
.method-note { border-left:3px solid var(--leaf); padding:3px 0 3px 18px; color:#5d695f; font-size:12px; line-height:1.75; margin-top:20px; }
.resources-section { background:var(--deep); color:var(--paper); padding:63px 40px; }
.resources-inner { max-width:1160px; margin:auto; display:flex; justify-content:space-between; align-items:center; gap:25px; }
.resources-section .section-kicker { color:var(--leaf); }.resources-section h2 { font-family:Georgia,"Times New Roman",serif; font-weight:400; font-size:32px; margin:9px 0; }
.resource-links { display:flex; flex-wrap:wrap; gap:10px; }
.resource-links a { display:inline-flex; min-height:44px; align-items:center; padding:12px 16px; border:1px solid rgba(244,240,229,.34); color:var(--paper); text-decoration:none; font-size:10px; }
.resource-links a:hover,.resource-links a:focus-visible { color:var(--forest); background:var(--leaf); border-color:var(--leaf); }
.site-footer { max-width:1160px; margin:auto; padding:20px 40px; display:flex; justify-content:space-between; color:#bac7b8; font-size:9px; letter-spacing:.05em; }
a:focus-visible,button:focus-visible { outline:3px solid var(--orange) !important; outline-offset:3px; }
@media(max-width:850px) {
 .site-header { padding:19px 24px; }.hero { padding:48px 24px 54px; gap:15px; }.hero h1 { font-size:clamp(45px,8vw,68px); }
 .orbit-stage { transform:scale(.82); transform-origin:center; margin:0 -40px; }.status-inner { padding:15px 24px; }
 .paper-section,.dataset-section,.method-section { padding:64px 24px; }#demo { padding:64px 24px !important; }.demo-layout,.dataset-layout,.method-grid { gap:32px; }.demo-layout { grid-template-columns:1fr; background:var(--paper) !important; }.demo-layout > .demo-copy,.demo-layout > .demo-panel { width:100% !important; min-width:0; }
 .resources-section { padding:52px 24px; }.site-footer { padding:18px 24px; }
}
@media(max-width:620px) {
 .site-header { padding:17px 18px; }.header-links { gap:14px; }.header-links a { font-size:10px; }.header-links a:first-child { display:none; }
 .hero { display:flex; flex-direction:column; align-items:stretch; padding:43px 20px 40px; gap:0; }.hero h1 { font-size:52px; max-width:520px; }.hero-copy { font-size:13px; }
 .hero-actions { gap:13px; flex-wrap:wrap; }.orbit-stage { height:264px; transform:scale(.72); transform-origin:top center; margin:12px 0 -70px; }
 .orbit { width:280px; height:280px; }.orbit-core { width:158px; height:158px; }.status-inner { padding:14px 20px; align-items:flex-start; }
 .paper-section,.dataset-section,.method-section { padding:53px 20px; }#demo { padding:53px 20px !important; }.demo-layout,.dataset-layout,.method-grid { grid-template-columns:1fr; gap:28px; }
 #demo .demo-panel { padding:20px; }.dataset-heading { align-items:start; flex-direction:column; }.total-figure { text-align:left; }.total-figure strong { display:inline; font-size:26px; margin-right:6px; }
 .category-row { grid-template-columns:100px 1fr 42px; gap:9px; min-height:47px; }.category-name,.category-count { font-size:11px; }
 .fact-row { grid-template-columns:96px 1fr; gap:12px; }.resources-inner { display:block; }.resource-links { margin-top:20px; }.site-footer { padding:16px 20px; gap:12px; flex-wrap:wrap; }
}
@media(prefers-reduced-motion:reduce) { *,*::before,*::after { scroll-behavior:auto !important; animation-duration:.01ms !important; transition-duration:.01ms !important; } }
"""


def build_app():
    ready_notice = (
        "A compatible trained model is loaded. Predictions below come from that model."
        if MODEL_READY
        else "This project does not currently include trained weights. Upload and classification are disabled; no predictions are being generated."
    )
    notice_class = "demo-status ready" if MODEL_READY else "demo-status"
    with gr.Blocks(
        title="CleanTech — Waste, understood",
        css=CSS,
        theme=gr.themes.Base(
            primary_hue=gr.themes.colors.green,
            secondary_hue=gr.themes.colors.lime,
            neutral_hue=gr.themes.colors.stone,
            font=["sans-serif"],
        ),
    ) as demo:
        gr.HTML(
            f"""
            <div class="cleantech-shell">
              <header class="site-header">
                <a class="brand" href="#top" aria-label="CleanTech home"><span class="brand-mark" aria-hidden="true"><span>↻</span></span>cleantech</a>
                <nav class="header-links" aria-label="Main navigation">
                  <a href="#dataset">Dataset</a><a href="#approach">Approach</a><a href="#resources">Resources</a>
                </nav>
              </header>
              <section class="hero" id="top" aria-labelledby="hero-title">
                <div>
                  <div class="eyebrow">A circular-economy learning project</div>
                  <h1 id="hero-title">Waste,<br><em>understood.</em></h1>
                  <p class="hero-copy">An exploration of transfer learning for everyday waste sorting. CleanTech studies how a camera-based classifier could help identify common recyclable materials—with the process and current limitations out in the open.</p>
                  <div class="hero-actions"><a class="hero-link" href="#demo">Explore the demo <span aria-hidden="true">↓</span></a><span class="hero-note">Built for transparency, not guesswork.</span></div>
                </div>
                <div class="orbit-stage" aria-label="Illustration of materials moving through a circular sorting process">
                  <span class="orbit-label label-top">observe</span><span class="orbit-label label-bottom">learn · sort · repeat</span>
                  <div class="orbit"></div><div class="orbit-core"><div class="core-symbol" aria-hidden="true">↻</div></div>
                  <div class="orbit-tag">MATERIALS IN MOTION · 06 CLASSES</div>
                </div>
              </section>
              <div class="status-wrap" role="status" aria-live="polite"><div class="status-inner">{status_copy()}</div></div>
            </div>"""
        )
        with gr.Group(elem_id="demo"):
            with gr.Row(elem_classes=["demo-layout"]):
                with gr.Column(elem_classes=["demo-copy"]):
                    gr.HTML(
                        """
                        <div class="section-kicker">01 / Try the classifier</div>
                        <h2 class="section-title">A demo with its limits in plain sight.</h2>
                        <p class="section-intro">The intended experience is simple: provide a waste image and let the trained model estimate a category. This Space only enables that step when a real, compatible model export is present.</p>"""
                    )
                with gr.Column(elem_classes=["demo-panel"]):
                    gr.HTML(
                        f"""
                        <h3>Image classification</h3>
                        <p>Model status: {escape(MODEL_MESSAGE)}</p>
                        <div class="{notice_class}" role="status">{ready_notice}</div>
                        <p class="demo-help">When enabled, images are converted to RGB and resized to 124 × 124 pixels, matching the notebook input. Predictions are model outputs—not recycling instructions.</p>"""
                    )
                    image_input = gr.Image(
                        label="Choose a waste image" if MODEL_READY else "Image upload disabled — trained model required",
                        type="pil",
                        sources=["upload"],
                        height=280 if MODEL_READY else 112,
                        interactive=MODEL_READY,
                        elem_id="image-input",
                    )
                    classify_button = gr.Button(
                        "Classify image",
                        variant="primary",
                        interactive=MODEL_READY,
                        elem_id="classify-button",
                    )
                    prediction_output = gr.Label(
                        label="Model scores",
                        num_top_classes=6,
                        visible=MODEL_READY,
                        elem_id="prediction-output",
                    )
                    classify_button.click(
                        fn=lambda image: classify_image(image, MODEL),
                        inputs=image_input,
                        outputs=prediction_output,
                    )
        gr.HTML(
            f"""
            <section class="dataset-section" id="dataset" aria-labelledby="dataset-title">
              <div class="section-inner">
                <div class="dataset-heading">
                  <div><div class="section-kicker">02 / The material library</div><h2 class="section-title" id="dataset-title">Six categories.<br>A visible starting point.</h2>
                  <p class="section-intro">Reference image counts supplied for the project dataset. They describe the collection—not model accuracy or predicted results.</p></div>
                  <div class="total-figure"><strong>{DATASET_TOTAL:,}</strong> reference images</div>
                </div>
                <div class="dataset-layout">
                  <div>
                    <div class="dataset-list" role="list" aria-label="Reference image counts by material">
                      {build_category_strip()}
                    </div>
                    <p class="dataset-caption">Bar lengths show each category’s share of the 2,527-image total. Dataset files are not included in this repository or Space.</p>
                  </div>
                  <aside class="dataset-aside" aria-label="Project workflow">
                    <h3>From image to insight</h3>
                    <div class="flow-step"><span class="flow-number">01</span><span><strong>Collect</strong><small>Six labeled material categories form the notebook’s image dataset.</small></span></div>
                    <div class="flow-rule" aria-hidden="true"></div>
                    <div class="flow-step"><span class="flow-number">02</span><span><strong>Adapt</strong><small>EfficientNetV2B2 transfer learning is explored at 124 × 124 RGB.</small></span></div>
                    <div class="flow-rule" aria-hidden="true"></div>
                    <div class="flow-step"><span class="flow-number">03</span><span><strong>Classify</strong><small>Inference is available only after compatible trained weights are supplied.</small></span></div>
                  </aside>
                </div>
              </div>
            </section>
            <section class="method-section" id="approach" aria-labelledby="approach-title">
              <div class="section-inner method-grid">
                <div><div class="section-kicker">03 / Method</div><h2 class="section-title" id="approach-title">A transfer-learning study, not a finished product.</h2>
                <p class="section-intro">The notebook builds a six-class image-classification workflow with an EfficientNetV2B2 backbone. Model training and evaluation belong to the notebook; this public app does not claim a measured accuracy or validated sorting performance.</p>
                <p class="method-note">The original notebook contains training, evaluation, and demo code, but this repository has no committed trained model. The uploaded dataset archive is also absent. Until weights are provided, classification stays off.</p></div>
                <div class="method-facts" role="list" aria-label="Model approach">
                  <div class="fact-row"><span>Backbone</span><strong>EfficientNetV2B2 · ImageNet initialization</strong></div>
                  <div class="fact-row"><span>Input</span><strong>124 × 124 pixels · RGB</strong></div>
                  <div class="fact-row"><span>Output order</span><strong>cardboard · glass · metal · paper · plastic · trash</strong></div>
                  <div class="fact-row"><span>Training</span><strong>Notebook workflow · 15-epoch limit with early stopping</strong></div>
                  <div class="fact-row"><span>Weights</span><strong>{"Loaded" if MODEL_READY else "Not included · demo disabled"}</strong></div>
                </div>
              </div>
            </section>
            <section class="resources-section" id="resources" aria-labelledby="resources-title">
              <div class="resources-inner">
                <div><div class="section-kicker">04 / Go deeper</div><h2 id="resources-title">The work behind the interface.</h2></div>
                <nav class="resource-links" aria-label="Project resources">
                  <a href="https://github.com/dineshkarthik18/CleanTech-Waste-Management-Transfer-Learning/blob/main/cleantech_Transforming_Waste_Management_With_Transfer_Learning.ipynb" target="_blank" rel="noopener noreferrer">Open notebook ↗</a>
                  <a href="https://github.com/dineshkarthik18/CleanTech-Waste-Management-Transfer-Learning/blob/main/project%20report.pdf" target="_blank" rel="noopener noreferrer">Read project report ↗</a>
                  <a href="https://github.com/dineshkarthik18/CleanTech-Waste-Management-Transfer-Learning/tree/main/Video%20Demo" target="_blank" rel="noopener noreferrer">Watch demos ↗</a>
                </nav>
              </div>
            </section>
            <footer class="site-footer"><span>CleanTech · Transfer learning for waste understanding</span><span>Research prototype · Model status disclosed</span></footer>"""
        )
    return demo


demo = build_app()


if __name__ == "__main__":
    demo.launch()
