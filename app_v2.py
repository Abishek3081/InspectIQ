"""Product-aware InspectIQ dashboard; original app.py and API remain intact."""
from pathlib import Path
import json
import math
import streamlit as st

from src.inspectiq.dashboard_profiles import (LEGACY_KEY, catalog, fit_uploaded_profile,
                                               safe_filename, verified_evaluation)
from src.inspectiq.profiles import MIN_NORMAL, MAX_NORMAL
from src.inspectiq.visuals import decode_image, overlay_heatmap
from src.inspectiq.storage import record, history, export_csv

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
BASE = ARTIFACTS / "model_bundle.pt"
EXTENSIONS = ["png", "jpg", "jpeg", "webp", "bmp"]

st.set_page_config(page_title="InspectIQ | Product Inspection", layout="wide", page_icon="🔍")


@st.cache_resource(max_entries=3)
def load_engine(path: str, modified: int):
    from src.inspectiq.engine import InspectionEngine
    return InspectionEngine(path)


def show_profiles(products, warnings):
    st.title("Product profiles")
    st.write("Create a profile from verified defect-free images, then inspect new images against it.")
    for warning in warnings:
        st.warning(warning)
    rows = []
    for product in products:
        info = product.metadata or {}
        rows.append({
            "Product": product.label,
            "Reference images": info.get("reference_count"),
            "Calibration images": info.get("calibration_count"),
            "Threshold": info.get("thresholds", {}).get("patch"),
            "Model": "Ready" if product.ready else "Missing",
        })
    st.dataframe(rows, hide_index=True)
    st.subheader("Create a product profile")
    st.caption(f"Upload {MIN_NORMAL}–{MAX_NORMAL} distinct, defect-free images of one product under representative capture conditions. Prefer 80 or more. Keep separate images for testing.")
    if not BASE.is_file():
        st.warning("The original encoder bundle is required to create a profile. Restore artifacts/model_bundle.pt.")
    with st.form("new_profile", clear_on_submit=False):
        product_id = st.text_input("Product ID", placeholder="ceramic-mug", help="Lowercase letters, digits, hyphens and underscores. Use a new ID for recalibration.")
        uploads = st.file_uploader("Normal reference images", type=EXTENSIONS,
                                   accept_multiple_files=True, max_upload_size=12)
        confirmed = st.checkbox("I have checked that all reference images are defect-free and belong to this product.")
        submit = st.form_submit_button("Calibrate product", type="primary", disabled=not BASE.is_file())
    st.caption("CPU calibration may take several minutes. Limit: 12 MB per file, 256 MiB per calibration. Reference uploads are temporarily staged; only derived model features and metadata are saved permanently.")
    if submit:
        if not confirmed:
            st.error("Confirm that the uploaded reference images are defect-free.")
            return
        status = st.empty()
        try:
            with st.spinner("Creating product profile…"):
                profile = fit_uploaded_profile(product_id, uploads or [], ARTIFACTS,
                                               progress=lambda message: status.info(message))
        except Exception as exc:
            status.empty()
            st.error(f"Calibration failed: {exc}")
            return
        status.empty()
        st.session_state["pending_product"] = profile["product_id"]
        st.session_state["notice"] = f"Profile {profile['product_id']} created successfully."
        st.rerun()


def show_inspection(product):
    st.title("Inspect products")
    if not product.ready:
        st.warning("This product's model bundle is missing.")
        return
    st.caption(f"Active profile: {product.label} · CPU inference")
    if product.metadata:
        info = product.metadata
        a, b, c = st.columns(3)
        a.metric("Reference images", info["reference_count"])
        b.metric("Calibration images", info["calibration_count"])
        c.metric("Anomaly threshold", f"{info['thresholds']['patch']:.4f}")
    else:
        st.info("The original bottle profile is calibrated for MVTec AD bottle images only.")
    files = st.file_uploader("Images to inspect", type=EXTENSIONS, accept_multiple_files=True,
                             max_upload_size=12, key="inspect_" + product.key)
    sample_paths = [ROOT / "data" / f for f in ("normal_sample.png", "defect_sample.png")]
    if product.key == LEGACY_KEY:
        a, b = st.columns(2)
        run = a.button("Inspect uploaded images", disabled=not files or len(files) > 20, type="primary")
        samples = b.button("Inspect bottle samples", disabled=not all(p.is_file() for p in sample_paths))
    else:
        run = st.button("Inspect uploaded images", disabled=not files or len(files) > 20, type="primary")
        samples = False
    if files and len(files) > 20:
        st.warning("Select at most 20 images per inspection batch.")
    try:
        version = (product.key, product.model.stat().st_mtime_ns)
    except OSError as exc:
        st.error(f"Model unavailable: {exc}")
        return
    if run or samples:
        batch = {"version": version, "results": [], "errors": []}
        st.session_state["product_batch"] = batch
        progress = st.progress(0, text="Loading product model…")
        try:
            inputs = ([(p.name, p.read_bytes()) for p in sample_paths] if samples
                      else [(safe_filename(f.name), f.getvalue()) for f in files])
            engine = load_engine(str(product.model), version[1])
            if product.metadata and float(engine.threshold) != float(product.metadata["thresholds"]["patch"]):
                raise ValueError("Model threshold does not match product metadata.")
            for index, (name, payload) in enumerate(inputs, 1):
                try:
                    image = decode_image(payload)
                    result = engine.predict(image)
                    if not all(math.isfinite(float(result[k])) for k in ("score", "threshold", "latency_ms")):
                        raise ValueError("Non-finite prediction")
                    overlay = overlay_heatmap(image, result["heatmap"])
                    image.thumbnail((850, 850))
                    row_id = record(product.history, name, result)
                    batch["results"].append({"id": row_id, "filename": name, "original": image,
                        "overlay": overlay, **{k:v for k,v in result.items() if k != "heatmap"}})
                except Exception as exc:
                    batch["errors"].append(f"{name}: {exc}")
                progress.progress(index / len(inputs), text=f"Inspected {index}/{len(inputs)}")
        except Exception as exc:
            batch["errors"].append(f"Model unavailable: {exc}")
        finally:
            progress.empty()
    batch = st.session_state.get("product_batch", {})
    if batch.get("version") != version:
        st.info("Upload images of the selected product to begin.")
        return
    for error in batch["errors"]:
        st.error(error)
    results = batch["results"]
    if not results:
        return
    a, b, c = st.columns(3)
    a.metric("Inspected", len(results))
    b.metric("Normal", sum(r["decision"] == "NORMAL" for r in results))
    c.metric("Anomaly flagged", sum(r["decision"] == "ANOMALY" for r in results))
    st.dataframe([{k:r[k] for k in ("id", "filename", "decision", "score", "threshold", "latency_ms")}
                  for r in results], hide_index=True)
    selected = st.selectbox("Review an image", range(len(results)),
                            format_func=lambda i: f"{results[i]['filename']} — {results[i]['decision']}")
    result = results[selected]
    (st.error if result["decision"] == "ANOMALY" else st.success)(
        "Anomaly flagged — inspect manually" if result["decision"] == "ANOMALY"
        else "Normal — within the calibrated threshold")
    a, b, c = st.columns(3)
    a.metric("Anomaly score", f"{result['score']:.4f}")
    b.metric("Decision threshold", f"{result['threshold']:.4f}")
    c.metric("CPU inference", f"{result['latency_ms']:.1f} ms")
    left, right = st.columns(2)
    left.image(result["original"], caption="Original image", width="stretch")
    right.image(result["overlay"], caption="Anomaly evidence", width="stretch")
    st.caption("Heatmap: fixed feature-distance scale 0–0.5 (higher values clipped), qualitative evidence only. Not a defect probability or validated segmentation mask.")


def percent(value):
    return "—" if value is None else f"{float(value):.2%}"


def show_benchmarks(product):
    st.title("Model benchmarks")
    st.caption(f"Active profile: {product.label}")
    try:
        if product.key == LEGACY_KEY:
            path = ARTIFACTS / "report.json"
            if not path.is_file():
                st.info("Original benchmark report not available.")
                return
            report = json.loads(path.read_text(encoding="utf-8"))
            patch, global_ = report["metrics"]["patch"], report["metrics"]["global"]
            total = sum(patch[k] for k in ("tn", "fp", "fn", "tp"))
            m = {**patch, "roc_auc": patch["auroc"], "accuracy": (patch["tp"]+patch["tn"])/total,
                 "confusion": {k:patch[k] for k in ("tn", "fp", "fn", "tp")}, "test_count": total}
            st.caption(f"Dataset: {report['dataset']} · {total} held-out images")
        else:
            report = verified_evaluation(product)
            if report is None:
                st.info("Profile calibrated, but no independent test report is available yet.")
                st.caption("Evaluate separately labeled, unseen images with evaluate_product.py.")
                return
            m = report["metrics"]
            st.caption(f"{m['test_count']} labeled test images · fixed threshold {report['threshold']:.4f}")
        a, b, c, d = st.columns(4)
        a.metric("AUROC", f"{m['roc_auc']:.4f}")
        b.metric("Accuracy", percent(m["accuracy"]))
        c.metric("Defect recall", percent(m["recall"]))
        d.metric("F1 score", percent(m["f1"]))
        st.subheader("Decision outcomes")
        cols = st.columns(4)
        for col, label, key in zip(cols, ["Correct normals", "False positives", "Missed defects", "Correct anomalies"],
                                   ["tn", "fp", "fn", "tp"]):
            col.metric(label, m["confusion"][key])
        st.caption(f"False-positive rate: {percent(m['false_positive_rate'])}")
        if product.key == LEGACY_KEY:
            st.dataframe([{"Method": name, **{k: metrics[k] for k in ("auroc", "average_precision", "precision", "recall", "f1")}}
                          for name, metrics in [("Global", global_), ("Patch", patch)]], hide_index=True)
            a, b = st.columns(2)
            a.metric("Recorded median", f"{report['median_latency_ms']:.2f} ms")
            b.metric("Recorded P95", f"{report['p95_latency_ms']:.2f} ms")
            st.caption(f"Historical Colab device: {report['device']}; not current CPU inference.")
        else:
            st.subheader("Results by test category")
            st.dataframe([{"Category": k, **v} for k, v in m["by_group"].items()], hide_index=True)
            a, b = st.columns(2)
            a.metric("Median CPU latency", f"{m['median_inference_ms']:.1f} ms")
            b.metric("P95 CPU latency", f"{m['p95_inference_ms']:.1f} ms")
            st.caption("Model inference only; excludes decoding and initialization.")
            st.download_button("Export evaluation report", json.dumps(report, indent=2),
                               file_name=f"{product.key}_evaluation.json", mime="application/json")
        st.warning("Retrospective test metrics do not establish production reliability or generalization to different cameras and products.")
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError, AttributeError) as exc:
        st.error(f"Benchmark unavailable: {exc}")


def show_history(product):
    st.title("Inspection history")
    st.caption(f"Active profile: {product.label} · Only inspection metadata is persisted.")
    if not product.history.exists():
        st.info("No inspection records for this product yet.")
        return
    try:
        rows = history(product.history, limit=1000)
        if not rows:
            st.info("No inspection records for this product yet.")
            return
        st.dataframe(rows, hide_index=True)
        st.download_button("Export CSV", export_csv(rows),
            file_name=f"inspectiq_{product.key.replace('@', '')}_history.csv", mime="text/csv")
        st.caption("Showing the latest 1,000 records.")
    except Exception as exc:
        st.error(f"History unavailable: {exc}")


products, warnings = catalog(ARTIFACTS)
by_key = {product.key: product for product in products}
if "pending_product" in st.session_state:
    pending = st.session_state.pop("pending_product")
    if pending in by_key:
        st.session_state["active_product"] = pending
if st.session_state.get("active_product") not in by_key:
    st.session_state["active_product"] = products[0].key
with st.sidebar:
    st.title("InspectIQ")
    st.caption("Visual quality inspection")
    st.divider()
    key = st.selectbox("Active product", list(by_key), format_func=lambda k: by_key[k].label,
                       key="active_product")
    page = st.radio("Workspace", ["Inspect products", "Product profiles", "Model benchmarks", "Inspection history"])
    st.divider()
    st.caption(f"{sum(p.ready for p in products)} available models · Local CPU")
if "notice" in st.session_state:
    st.success(st.session_state.pop("notice"))
product = by_key[key]
if page == "Product profiles":
    show_profiles(products, warnings)
elif page == "Inspect products":
    show_inspection(product)
elif page == "Model benchmarks":
    show_benchmarks(product)
else:
    show_history(product)
st.divider()
st.caption("Research prototype · Not certified for production quality or safety decisions.")
