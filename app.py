"""InspectIQ local Streamlit dashboard. Uses the real fitted model artifact."""
from pathlib import Path
import json
import streamlit as st
from src.inspectiq.engine import InspectionEngine
from src.inspectiq.visuals import decode_image, overlay_heatmap
from src.inspectiq.storage import record, history, export_csv

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "artifacts" / "model_bundle.pt"
REPORT = ROOT / "artifacts" / "report.json"
DB = ROOT / "artifacts" / "inspection_history.sqlite3"

st.set_page_config(page_title="InspectIQ | Vision Inspection", layout="wide", page_icon="🔍")
st.title("InspectIQ")
st.caption("VISION INSPECTION LAB  /  Local CPU inference  /  Research prototype")
st.markdown("Inspect product images, visualize anomaly evidence, and review model performance.")

@st.cache_resource
def load_engine(path: str, modified: int):
    return InspectionEngine(path)

if not MODEL.exists():
    st.warning("Model bundle missing. Copy model_bundle.pt from your Colab run into artifacts/.")

inspect_tab, benchmark_tab, history_tab = st.tabs(["Inspect products", "Model benchmarks", "Inspection history"])

with inspect_tab:
    st.subheader("Inspection workspace")
    st.caption("Model scope: MVTec AD bottle category. Other products and camera conditions are out of distribution.")
    files = st.file_uploader(
        "Upload product images", type=["png", "jpg", "jpeg", "webp", "bmp"],
        accept_multiple_files=True, max_upload_size=12
    )
    sample_paths = [ROOT / "data" / f for f in ("normal_sample.png", "defect_sample.png")]
    samples_ready = all(p.exists() for p in sample_paths)
    a, b = st.columns(2)
    run_upload = a.button("Inspect uploaded images", type="primary", disabled=not files or not MODEL.exists())
    run_samples = b.button("Inspect both sample images", disabled=not samples_ready or not MODEL.exists())

    if run_upload or run_samples:
        st.session_state["inspection_results"] = []
        st.session_state["inspection_errors"] = []
        inputs = ([(p.name, p.read_bytes()) for p in sample_paths] if run_samples
                  else [(f.name, f.getvalue()) for f in files[:20]])
        if not run_samples and len(files) > 20:
            st.warning("Only the first 20 uploads are processed per batch.")
        progress = st.progress(0, text="Loading model...")
        try:
            engine = load_engine(str(MODEL), MODEL.stat().st_mtime_ns)
            for index, (name, data) in enumerate(inputs):
                try:
                    image = decode_image(data)
                    result = engine.predict(image)
                    overlay = overlay_heatmap(image, result["heatmap"])
                    image.thumbnail((850, 850))
                    row_id = record(DB, name, result)
                    st.session_state["inspection_results"].append({
                        "id": row_id, "filename": name, "original": image, "overlay": overlay,
                        **{k:v for k,v in result.items() if k != "heatmap"},
                    })
                except Exception as exc:
                    st.session_state["inspection_errors"].append(f"{name}: {exc}")
                progress.progress((index+1)/len(inputs), text=f"Inspected {index+1}/{len(inputs)}")
        except Exception as exc:
            st.error(f"Model could not be loaded: {exc}")
        finally:
            progress.empty()

    results = st.session_state.get("inspection_results", [])
    for error in st.session_state.get("inspection_errors", []):
        st.error(error)
    if results:
        cols = st.columns(3)
        cols[0].metric("Inspected", len(results))
        cols[1].metric("Normal", sum(r["decision"] == "NORMAL" for r in results))
        cols[2].metric("Anomaly flagged", sum(r["decision"] == "ANOMALY" for r in results))
        st.divider()
        selected = st.selectbox("Inspect result", range(len(results)),
            format_func=lambda i: f"{results[i]['filename']} — {results[i]['decision']} (#{results[i]['id']})")
        r = results[selected]
        if r["decision"] == "ANOMALY":
            st.error("ANOMALY FLAGGED — review recommended")
        else:
            st.success("NORMAL — within the calibrated operating threshold")
        kpi = st.columns(3)
        kpi[0].metric("Anomaly score", f"{r['score']:.4f}")
        kpi[1].metric("Decision threshold", f"{r['threshold']:.4f}")
        kpi[2].metric("CPU inference", f"{r['latency_ms']:.1f} ms")
        left, right = st.columns(2)
        left.image(r["original"], caption="Original product image", width="stretch")
        right.image(r["overlay"], caption="Anomaly evidence overlay", width="stretch")
        st.caption("Fixed local-feature-distance display scale: 0 to 0.5 (values above 0.5 clipped). Brighter regions indicate greater distance from normal reference features. This is qualitative localization, not a validated segmentation mask or defect probability.")
        st.dataframe([{k:r[k] for k in ("id","filename","decision","score","threshold","latency_ms")}
                      for r in results], hide_index=True)
    else:
        st.info("Upload images or inspect the two local sample files to begin.")

with benchmark_tab:
    st.subheader("Held-out evaluation")
    if REPORT.exists():
        try:
            report = json.loads(REPORT.read_text(encoding="utf-8"))
            patch = report["metrics"]["patch"]
            global_ = report["metrics"]["global"]
            total = patch["tp"]+patch["tn"]+patch["fp"]+patch["fn"]
            c = st.columns(4)
            c[0].metric("Patch AUROC", f"{patch['auroc']:.3f}")
            c[1].metric("Patch F1", f"{patch['f1']:.2%}")
            c[2].metric("Defect recall", f"{patch['recall']:.2%}")
            c[3].metric("Accuracy", f"{(patch['tp']+patch['tn'])/total:.2%}")
            st.caption(f"Dataset: {report['dataset']} | {report['test_count']} held-out test images")
            st.dataframe([{"method":name, **{key:metrics[key] for key in
                ("auroc","average_precision","precision","recall","f1","false_positive_rate")}}
                for name,metrics in [("Global",global_),("Patch",patch)]], hide_index=True)
            st.markdown("**Confusion counts — patch model**")
            a,b,c,d = st.columns(4)
            for col,label,key in [(a,"True normal","tn"),(b,"False positive","fp"),
                                  (c,"Missed defect","fn"),(d,"True defect","tp")]:
                col.metric(label, patch[key])
            matrix = ROOT / "artifacts" / "confusion_matrices.png"
            if matrix.exists():
                st.image(str(matrix), caption="Colab model comparison")
            st.warning(f"Normal-image false-positive rate: {patch['false_positive_rate']:.1%}. Perfect AUROC on this test set is not a claim of perfect classification or real-world generalization.")
            st.markdown("**Recorded GPU benchmark**")
            a,b = st.columns(2)
            a.metric("Median", f"{report['median_latency_ms']:.2f} ms")
            b.metric("P95", f"{report['p95_latency_ms']:.2f} ms")
            st.caption(f"Device: {report['device']} — historical Colab benchmark, not current CPU latency.")
            with st.expander("Experiment configuration"):
                st.json(report)
        except (ValueError, KeyError, TypeError, ZeroDivisionError) as exc:
            st.error(f"Unable to read benchmark report: {exc}")
    else:
        st.info("Copy report.json into artifacts/ to display the real experiment metrics.")

with history_tab:
    st.subheader("Persistent inspection log")
    st.caption("Only inspection metadata is stored locally in SQLite; uploaded image files are not retained.")
    rows = history(DB)
    if rows:
        st.dataframe(rows, hide_index=True)
        st.download_button("Download history (CSV)", data=export_csv(rows),
            file_name="inspectiq_history.csv", mime="text/csv")
    else:
        st.info("No inspections recorded yet.")

st.divider()
st.caption("InspectIQ · MVTec AD noncommercial research prototype · Not a certified production inspection system.")
