"""Dataset Explorer page: Numerical Data, Medical Image Data, and Live Sensor Data."""

from __future__ import annotations

import time
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.losses import compute_metrics
from core.tf_engine import build_and_train_tf_cnn, get_tf_status
from modules.data_pipeline import (
    SAMPLE_DATASETS,
    infer_task_type,
    load_sample_dataset,
    parse_uploaded_tabular,
    prepare_tabular_dataset,
)
from modules.medical_image import (
    MEDICAL_OPEN_DATASET_GUIDES,
    PYDICOM_AVAILABLE,
    generate_medical_phantom_dataset,
    load_image_from_bytes,
    numpy_image_classifier_fallback,
    preprocess_image_batch,
)
from modules.sensor_pipeline import (
    ARDUINO_ESP32_SKETCH,
    MQTT_AVAILABLE,
    PYSERIAL_AVAILABLE,
    fetch_http_sensor_reading,
    fetch_mqtt_snapshot,
    generate_simulated_sensor_batch,
    generate_simulated_sensor_reading,
    list_serial_ports,
    read_usb_serial_lines,
)
from utils.ui_components import get_theme, render_page_header, render_save_experiment_widget
from visualizations.nn_visualizer import plot_confusion_matrix, plot_training_curves


def _render_numerical_tab(theme: str) -> None:
    st.subheader("A. Numerical Dataset Pipeline")
    source_mode = st.radio(
        "Data Source",
        ["Built-in Sample Datasets", "Upload CSV / Excel"],
        horizontal=True,
        key="num_src_mode",
    )

    df = None
    default_target = None
    dataset_name = "Sample Dataset"

    if source_mode == "Built-in Sample Datasets":
        ds_choice = st.selectbox("Select Sample Dataset", list(SAMPLE_DATASETS.keys()), key="num_sample_sel")
        st.caption(SAMPLE_DATASETS[ds_choice]["description"])
        df, default_target, _ = load_sample_dataset(ds_choice)
        dataset_name = ds_choice
    else:
        uploaded = st.file_uploader("Upload CSV or Excel (.xlsx/.xls)", type=["csv", "xlsx", "xls"], key="num_upload")
        if uploaded is not None:
            try:
                df = parse_uploaded_tabular(uploaded.getvalue(), uploaded.name)
                dataset_name = uploaded.name
                default_target = df.columns[-1]
            except Exception as exc:
                st.error(f"Could not parse file: {exc}")
                return
        else:
            st.info("Upload a CSV/Excel file above or switch to Built-in Sample Datasets.")
            return

    st.markdown("##### Data Preview & Missing Value Audit")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", len(df))
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing Cells", int(df.isna().sum().sum()))
    st.dataframe(df.head(12), use_container_width=True)

    st.markdown("##### Preprocessing Configuration")
    col_a, col_b = st.columns(2)
    with col_a:
        all_cols = list(df.columns)
        t_idx = all_cols.index(default_target) if default_target in all_cols else len(all_cols) - 1
        target_col = st.selectbox("Target Column", all_cols, index=t_idx, key="num_target")
        available_features = [c for c in all_cols if c != target_col]
        selected_features = st.multiselect(
            "Feature Columns", available_features, default=available_features, key="num_feats"
        )
        inferred = infer_task_type(df[target_col])
        task_type = st.selectbox(
            "Task Type",
            ["classification", "regression"],
            index=0 if inferred == "classification" else 1,
            key="num_task",
        )

    with col_b:
        missing_strategy = st.selectbox(
            "Missing Value Handling",
            ["mean", "median", "mode", "drop"],
            key="num_missing",
        )
        scaling = st.selectbox(
            "Feature Scaling",
            ["standard", "minmax", "none"],
            format_func=lambda x: {
                "standard": "Z-Score Standardization (mean=0, std=1)",
                "minmax": "Min-Max Normalization ([0, 1])",
                "none": "None (Raw Values)",
            }[x],
            key="num_scale",
        )
        test_size = st.slider("Test Split Ratio", 0.1, 0.4, 0.2, 0.05, key="num_split")

    if st.button("Process & Set as Active Dataset", type="primary", key="num_apply_btn"):
        try:
            prepared = prepare_tabular_dataset(
                df=df,
                feature_cols=selected_features,
                target_col=target_col,
                missing_strategy=missing_strategy,
                scaling=scaling,
                test_size=test_size,
                task_type=task_type,
                dataset_name=dataset_name,
            )
            st.session_state["active_dataset"] = prepared
            st.success(
                f"Active dataset updated: **{dataset_name}** | Train: {len(prepared['X_train'])} | "
                f"Test: {len(prepared['X_test'])} | Features: {prepared['num_features']} | Task: {task_type}"
            )
        except Exception as exc:
            st.error(f"Preprocessing error: {exc}")

    # Visual correlation / distribution chart
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] >= 2:
        with st.expander("Exploratory Feature Visualizations", expanded=False):
            plot_template = "plotly_white" if theme == "light" else "plotly_dark"
            corr = num_df.iloc[:, :10].corr()
            fig_corr = px.imshow(
                corr, text_auto=".2f", color_continuous_scale="RdBu_r", title="Feature Correlation Matrix (Top 10 Numeric)"
            )
            fig_corr.update_layout(template=plot_template, height=380)
            st.plotly_chart(fig_corr, use_container_width=True)


def _render_medical_image_tab(theme: str) -> None:
    st.subheader("B. Medical Image Dataset & CNN / Transfer Learning Lab")
    st.caption(
        "Educational demonstration only — synthetic phantoms and uploaded images are not for clinical diagnosis."
    )

    tf_info = get_tf_status()
    col_s1, col_s2 = st.columns(2)
    col_s1.info(f"TensorFlow/Keras Engine: {'Ready (v' + tf_info['version'] + ')' if tf_info['available'] else 'Unavailable (NumPy fallback active)'}")
    col_s2.info(f"DICOM Support (pydicom): {'Enabled' if PYDICOM_AVAILABLE else 'Not installed (PNG/JPG/JPEG active)'}")

    img_source = st.radio(
        "Medical Image Source",
        ["Synthetic De-Identified Educational Phantoms", "Upload PNG / JPG / JPEG / DICOM Images"],
        horizontal=True,
        key="med_img_src",
    )

    c_p1, c_p2, c_p3 = st.columns(3)
    img_size = c_p1.selectbox("Resize Dimension", [32, 64, 96], index=1, key="med_resize")
    color_mode = c_p2.selectbox("Channel Mode", ["RGB (3-ch)", "Grayscale (1-ch)"], key="med_color")
    norm_mode = c_p3.selectbox("Pixel Normalization", ["[0, 1]", "[-1, 1]"], key="med_norm")
    grayscale = color_mode.startswith("Grayscale")

    if img_source.startswith("Synthetic"):
        preset = st.selectbox(
            "Phantom Preset",
            ["Chest X-Ray Phantom (Normal vs Opacity)", "Brain MRI Phantom (Healthy vs Lesion)"],
            key="med_preset",
        )
        spc = st.slider("Samples per Class", 20, 80, 40, 10, key="med_spc")
        if st.button("Generate & Organize Medical Image Dataset", type="primary", key="med_gen_btn"):
            X_img, y_img, cls_names = generate_medical_phantom_dataset(
                preset=preset, samples_per_class=spc, image_size=img_size, grayscale=grayscale
            )
            st.session_state["med_raw_data"] = {
                "X": X_img,
                "y": y_img,
                "class_names": cls_names,
                "name": preset,
            }
            st.success(f"Generated {len(X_img)} synthetic medical images across classes: {', '.join(cls_names)}")
    else:
        st.markdown("Upload images into two class buckets (e.g., Normal vs Abnormal) for classification:")
        up_c1, up_c2 = st.columns(2)
        cls0_name = up_c1.text_input("Class 0 Label", value="Normal", key="med_c0_lbl")
        cls0_files = up_c1.file_uploader(
            f"Upload {cls0_name} Images", type=["png", "jpg", "jpeg", "dcm"], accept_multiple_files=True, key="med_c0_files"
        )
        cls1_name = up_c2.text_input("Class 1 Label", value="Abnormal", key="med_c1_lbl")
        cls1_files = up_c2.file_uploader(
            f"Upload {cls1_name} Images", type=["png", "jpg", "jpeg", "dcm"], accept_multiple_files=True, key="med_c1_files"
        )

        if st.button("Load & Organize Uploaded Images", type="primary", key="med_up_btn"):
            imgs, lbls, errs = [], [], []
            for f in cls0_files or []:
                try:
                    imgs.append(load_image_from_bytes(f.getvalue(), f.name, (img_size, img_size), grayscale))
                    lbls.append(0)
                except Exception as exc:
                    errs.append(f"{f.name}: {exc}")
            for f in cls1_files or []:
                try:
                    imgs.append(load_image_from_bytes(f.getvalue(), f.name, (img_size, img_size), grayscale))
                    lbls.append(1)
                except Exception as exc:
                    errs.append(f"{f.name}: {exc}")
            for e in errs:
                st.warning(e)
            if len(imgs) >= 6 and len(set(lbls)) >= 2:
                st.session_state["med_raw_data"] = {
                    "X": np.asarray(imgs, dtype=np.float32),
                    "y": np.asarray(lbls, dtype=int),
                    "class_names": [cls0_name, cls1_name],
                    "name": f"Uploaded Medical Set ({cls0_name} vs {cls1_name})",
                }
                st.success(f"Loaded {len(imgs)} images successfully.")
            else:
                st.error("Please upload at least 3 images in each class (6+ total).")

    med_data = st.session_state.get("med_raw_data")
    if med_data is not None:
        X_raw = med_data["X"]
        y_raw = med_data["y"]
        cls_names = med_data["class_names"]

        st.markdown("##### Image Preview Grid")
        prev_cols = st.columns(6)
        sample_indices = np.linspace(0, len(X_raw) - 1, min(6, len(X_raw)), dtype=int)
        for col, idx in zip(prev_cols, sample_indices):
            arr = X_raw[idx].astype(np.uint8)
            if arr.shape[-1] == 1:
                arr = arr[:, :, 0]
            col.image(arr, caption=cls_names[int(y_raw[idx])], use_container_width=True)

        st.markdown("##### Train CNN from Scratch or Transfer Learning")
        t1, t2, t3, t4 = st.columns(4)
        arch = t1.selectbox(
            "Architecture",
            ["custom_cnn", "mobilenetv2", "resnet50"],
            format_func=lambda x: {
                "custom_cnn": "Custom CNN (From Scratch)",
                "mobilenetv2": "Transfer Learning: MobileNetV2",
                "resnet50": "Transfer Learning: ResNet50",
            }[x],
            key="med_arch",
        )
        epochs = t2.slider("Epochs", 3, 25, 10, key="med_epochs")
        lr = t3.select_slider("Learning Rate", [0.0002, 0.0005, 0.001, 0.003, 0.005], value=0.001, key="med_lr")
        use_imagenet = t4.checkbox("Use ImageNet Weights", value=True, key="med_imnet")

        if st.button("Train Medical Image Model", type="primary", key="med_train_btn"):
            X_tr, X_val, y_tr, y_val = preprocess_image_batch(X_raw, y_raw, norm_mode=norm_mode)
            with st.spinner("Training image neural network..."):
                if tf_info["available"]:
                    res = build_and_train_tf_cnn(
                        X_tr,
                        y_tr,
                        X_val,
                        y_val,
                        num_classes=len(cls_names),
                        architecture=arch,
                        epochs=epochs,
                        learning_rate=lr,
                        use_imagenet_weights=use_imagenet,
                    )
                    engine_used = f"TensorFlow/Keras ({arch})"
                else:
                    res = numpy_image_classifier_fallback(
                        X_tr, y_tr, X_val, y_val, num_classes=len(cls_names), epochs=epochs, learning_rate=lr
                    )
                    engine_used = "NumPy Fallback"

                metrics, cm = compute_metrics(y_val, res["y_pred"], task_type="classification")
                st.session_state["med_train_res"] = {
                    "res": res,
                    "metrics": metrics,
                    "cm": cm,
                    "X_val": X_val,
                    "y_val": y_val,
                    "class_names": cls_names,
                    "engine": engine_used,
                    "arch": arch,
                    "dataset_name": med_data["name"],
                    "epochs": epochs,
                    "lr": lr,
                }

        if "med_train_res" in st.session_state:
            tr = st.session_state["med_train_res"]
            st.info(tr["res"].get("note", "Training complete."))
            m = tr["metrics"]
            mc1, mc2, mc3, mc4, mc5 = st.columns(5)
            mc1.metric("Accuracy", f"{m['accuracy']:.2%}")
            mc2.metric("Precision", f"{m['precision']:.3f}")
            mc3.metric("Recall", f"{m['recall']:.3f}")
            mc4.metric("F1 Score", f"{m['f1']:.3f}")
            mc5.metric("Parameters", f"{tr['res']['params']:,}")

            g1, g2 = st.columns([1.3, 1.0])
            with g1:
                st.plotly_chart(
                    plot_training_curves(tr["res"]["history"], "Accuracy", theme), use_container_width=True
                )
            with g2:
                if tr["cm"] is not None:
                    st.plotly_chart(
                        plot_confusion_matrix(tr["cm"], tr["class_names"], theme), use_container_width=True
                    )

            # Interactive single-image prediction check
            st.markdown("##### Single Validation Image Prediction")
            val_idx = st.slider("Select Validation Sample Index", 0, len(tr["X_val"]) - 1, 0, key="med_pred_idx")
            probs = tr["res"]["y_prob"][val_idx]
            pred_cls = int(tr["res"]["y_pred"][val_idx])
            true_cls = int(tr["y_val"][val_idx])
            pcol1, pcol2 = st.columns([1, 2])
            disp = tr["X_val"][val_idx]
            if norm_mode == "[-1, 1]":
                disp = (disp + 1.0) * 127.5
            else:
                disp = disp * 255.0
            disp = np.clip(disp, 0, 255).astype(np.uint8)
            if disp.shape[-1] == 1:
                disp = disp[:, :, 0]
            pcol1.image(disp, caption=f"True: {tr['class_names'][true_cls]}", width=160)
            pcol2.write(f"**Predicted:** {tr['class_names'][pred_cls]} ({probs[pred_cls]:.2%} confidence)")
            prob_df = pd.DataFrame({"Class": tr["class_names"], "Probability": [float(p) for p in probs]})
            pcol2.bar_chart(prob_df.set_index("Class"))

            render_save_experiment_widget(
                {
                    "name": f"Medical CNN ({tr['arch']})",
                    "module": "Medical Image Lab",
                    "engine": tr["engine"],
                    "dataset_name": tr["dataset_name"],
                    "task_type": "classification",
                    "architecture": tr["arch"],
                    "activation": "relu / softmax",
                    "optimizer": "adam",
                    "hyperparameters": {"epochs": tr["epochs"], "lr": tr["lr"], "image_size": img_size},
                    "metrics": tr["metrics"],
                    "history": tr["res"]["history"],
                    "confusion_matrix": tr["cm"].tolist() if tr["cm"] is not None else None,
                },
                key_prefix="med_save",
            )

    with st.expander("Open-Access De-Identified Educational Medical Datasets (Download Instructions)"):
        for guide in MEDICAL_OPEN_DATASET_GUIDES:
            st.markdown(f"- **{guide['name']}** ({guide['license']}) — [{guide['url']}]({guide['url']})  \n  {guide['notes']}")


def _render_sensor_tab(theme: str) -> None:
    st.subheader("C. Live Sensor Data Integration (ESP32 / Arduino / Simulator)")
    if "sensor_buffer" not in st.session_state:
        st.session_state["sensor_buffer"] = []
    if "sensor_running" not in st.session_state:
        st.session_state["sensor_running"] = False

    mode = st.radio(
        "Sensor Transport Mode",
        ["Built-in Sensor Simulator (No Hardware Required)", "USB Serial (ESP32 / Arduino)", "Wi-Fi / HTTP Endpoint", "MQTT Broker"],
        horizontal=True,
        key="sensor_mode",
    )

    if mode.startswith("Built-in"):
        c1, c2, c3, c4 = st.columns(4)
        noise = c1.slider("Signal Noise", 0.01, 0.4, 0.08, 0.01, key="sim_noise")
        inject_anom = c2.checkbox("Inject Anomaly", value=False, key="sim_anom")
        batch_n = c3.slider("Batch Burst Points", 10, 120, 30, key="sim_burst")
        auto_stream = c4.checkbox("Continuous Stream", value=st.session_state["sensor_running"], key="sim_stream")
        st.session_state["sensor_running"] = auto_stream

        b1, b2, b3 = st.columns(3)
        if b1.button("Record Single Packet", key="sim_one"):
            step = len(st.session_state["sensor_buffer"])
            st.session_state["sensor_buffer"].append(
                generate_simulated_sensor_reading(step, noise_level=noise, inject_anomaly=inject_anom)
            )
        if b2.button(f"Generate {batch_n}-Sample Burst", type="primary", key="sim_batch"):
            df_b = generate_simulated_sensor_batch(n_points=batch_n, anomaly_ratio=0.2 if inject_anom else 0.1, noise_level=noise)
            st.session_state["sensor_buffer"].extend(df_b.to_dict(orient="records"))
        if b3.button("Stop & Clear Buffer", key="sim_clear"):
            st.session_state["sensor_running"] = False
            st.session_state["sensor_buffer"] = []
            st.rerun()

        if st.session_state["sensor_running"]:
            step = len(st.session_state["sensor_buffer"])
            st.session_state["sensor_buffer"].append(
                generate_simulated_sensor_reading(step, noise_level=noise, inject_anomaly=inject_anom)
            )

    elif mode.startswith("USB Serial"):
        ports = list_serial_ports()
        st.info(f"pyserial: {'Installed' if PYSERIAL_AVAILABLE else 'Unavailable'} | Detected Ports: {ports if ports else 'None (Cloud/No USB device)'}")
        sc1, sc2, sc3 = st.columns(3)
        port_input = sc1.text_input("Serial Port (e.g. COM3 or /dev/ttyUSB0)", value=ports[0] if ports else "COM3", key="ser_port")
        baud = sc2.selectbox("Baud Rate", [9600, 57600, 115200, 230400], index=2, key="ser_baud")
        lines_n = sc3.slider("Lines to Read", 1, 30, 10, key="ser_lines")
        if st.button("Read USB Serial Packets", type="primary", key="ser_read_btn"):
            rows, err = read_usb_serial_lines(port_input, baud_rate=baud, max_lines=lines_n)
            if err:
                st.warning(f"{err} — Use the Built-in Sensor Simulator if running without physical hardware.")
            elif rows:
                st.session_state["sensor_buffer"].extend(rows)
                st.success(f"Captured {len(rows)} packets from {port_input}.")
            else:
                st.warning("Connected, but no valid JSON/CSV packets received within timeout.")

    elif mode.startswith("Wi-Fi"):
        hc1, hc2 = st.columns([3, 1])
        http_url = hc1.text_input("ESP32 / Arduino HTTP Endpoint URL", value="http://192.168.1.100/sensors", key="http_url")
        if hc2.button("Poll HTTP Endpoint", type="primary", key="http_poll_btn"):
            pkt, err = fetch_http_sensor_reading(http_url, step_idx=len(st.session_state["sensor_buffer"]))
            if err:
                st.warning(f"{err} — Ensure ESP32/Arduino is reachable on the same network, or use Simulator.")
            elif pkt:
                st.session_state["sensor_buffer"].append(pkt)
                st.success("Fetched HTTP sensor packet.")

    else:
        st.info(f"paho-mqtt: {'Installed' if MQTT_AVAILABLE else 'Not installed'}")
        mc1, mc2, mc3 = st.columns(3)
        broker = mc1.text_input("MQTT Broker Host", value="broker.hivemq.com", key="mqtt_host")
        mport = mc2.number_input("Port", value=1883, step=1, key="mqtt_port")
        topic = mc3.text_input("Topic", value="neurolab/sensors", key="mqtt_topic")
        if st.button("Collect MQTT Snapshot (1.5s)", type="primary", key="mqtt_btn"):
            rows, err = fetch_mqtt_snapshot(broker, int(mport), topic)
            if err:
                st.warning(err)
            elif rows:
                st.session_state["sensor_buffer"].extend(rows)
                st.success(f"Collected {len(rows)} MQTT messages.")
            else:
                st.info("No messages published to that topic during the 1.5s window.")

    with st.expander("ESP32 / Arduino Sample Firmware Sketch"):
        st.code(ARDUINO_ESP32_SKETCH, language="cpp")

    buf = st.session_state["sensor_buffer"]
    if buf:
        sdf = pd.DataFrame(buf)
        st.markdown(f"##### Live Sensor Stream ({len(sdf)} recorded packets)")
        num_cols = [c for c in sdf.columns if c not in ("timestamp", "step", "anomaly") and pd.api.types.is_numeric_dtype(sdf[c])]
        if num_cols:
            fig = go.Figure()
            recent = sdf.tail(100)
            for col in num_cols[:4]:
                fig.add_trace(go.Scatter(y=recent[col], mode="lines+markers", name=col, marker=dict(size=4)))
            fig.update_layout(
                template="plotly_white" if theme == "light" else "plotly_dark",
                height=340,
                title="Real-Time Multi-Channel Sensor Telemetry",
                xaxis_title="Sample Index",
                yaxis_title="Sensor Value",
            )
            st.plotly_chart(fig, use_container_width=True)

        st.dataframe(sdf.tail(10), use_container_width=True)

        ex1, ex2 = st.columns(2)
        csv_bytes = sdf.to_csv(index=False).encode("utf-8")
        ex1.download_button("Export Recorded Sensor CSV", data=csv_bytes, file_name="neurolab_sensor_data.csv", mime="text/csv", use_container_width=True)
        if "anomaly" in sdf.columns and len(sdf) >= 12 and sdf["anomaly"].nunique() >= 2:
            if ex2.button("Use Sensor Buffer as Active ML Dataset", type="primary", use_container_width=True, key="sensor_to_ds"):
                feats = [c for c in num_cols if c != "anomaly"]
                prepared = prepare_tabular_dataset(
                    df=sdf,
                    feature_cols=feats,
                    target_col="anomaly",
                    scaling="standard",
                    task_type="classification",
                    dataset_name="Live Sensor Anomaly Stream",
                )
                prepared["modality"] = "live_sensor"
                st.session_state["active_dataset"] = prepared
                st.success("Sensor telemetry loaded as active dataset for Neural Network training!")

        if st.session_state.get("sensor_running"):
            time.sleep(0.6)
            st.rerun()
    else:
        st.info("No sensor readings recorded yet. Click 'Generate Sample Burst' or 'Record Single Packet' to start.")


def render() -> None:
    theme = get_theme()
    render_page_header(
        "Dataset Explorer & Multi-Modal Inputs",
        "Ingest, preprocess, and analyze Numerical datasets, Medical Images, and Live IoT/Biomedical Sensors.",
        ["Numerical CSV/Excel", "Medical Images & DICOM", "ESP32 / Arduino / Simulator"],
    )

    tab1, tab2, tab3 = st.tabs(["📊 Numerical Data", "🏥 Medical Image Data", "📡 Live Sensor Data"])
    with tab1:
        _render_numerical_tab(theme)
    with tab2:
        _render_medical_image_tab(theme)
    with tab3:
        _render_sensor_tab(theme)
