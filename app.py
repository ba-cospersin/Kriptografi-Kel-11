from pathlib import Path
import json, secrets
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
import sbox_aes_custom as aes_mod

BASE_DIR = Path(__file__).resolve().parent
ART_DIR = BASE_DIR / "abc_catboost_artifacts"
CHART_DIR = ART_DIR / "charts"
MODEL_DIR = ART_DIR / "models"

st.set_page_config(page_title="ABC + CatBoost S-box Lab", page_icon="🔐", layout="wide")
st.title("Konstruksi dan Evaluasi 8-bit S-box")
st.caption("Discrete Artificial Bee Colony + CatBoost GPU | AES-128 custom S-box CBC demo")

required_files = [
    ART_DIR / "best_sbox.json", ART_DIR / "inverse_sbox.json",
    ART_DIR / "best_result.json", ART_DIR / "experiment_config.json",
    ART_DIR / "sbox_comparison.csv", ART_DIR / "image_metrics.json",
]
missing = [p.name for p in required_files if not p.exists()]
if missing:
    st.error("Artefak aplikasi tidak lengkap: " + ", ".join(missing))
    st.stop()

with open(ART_DIR / "best_sbox.json", encoding="utf-8") as f:
    best_sbox = np.asarray(json.load(f), dtype=np.uint8)
with open(ART_DIR / "inverse_sbox.json", encoding="utf-8") as f:
    inverse_sbox = np.asarray(json.load(f), dtype=np.uint8)
with open(ART_DIR / "best_result.json", encoding="utf-8") as f:
    best_result = json.load(f)
with open(ART_DIR / "experiment_config.json", encoding="utf-8") as f:
    config = json.load(f)
with open(ART_DIR / "image_metrics.json", encoding="utf-8") as f:
    image_metrics = json.load(f)

comparison = pd.read_csv(ART_DIR / "sbox_comparison.csv")
# Allowlist + explicit order: old/stale rows cannot appear in the public app.
comparison_order = [
    "ABC + CatBoost (hasil terpilih)",
    "S-box44 (Alamsyah et al.)",
    "AES standard S-box",
]
comparison = comparison[comparison["S-box"].isin(comparison_order)].copy()
comparison["S-box"] = pd.Categorical(comparison["S-box"], categories=comparison_order, ordered=True)
comparison = comparison.sort_values("S-box").reset_index(drop=True)
if comparison["S-box"].astype(str).tolist() != comparison_order:
    st.error("Tabel perbandingan harus berisi tepat tiga S-box: ABC + CatBoost, S-box44, dan AES standard.")
    st.stop()

# Structural validation before using the substitution tables.
if best_sbox.size != 256 or np.unique(best_sbox).size != 256:
    st.error("Best S-box bukan permutasi 0..255.")
    st.stop()
if not np.array_equal(inverse_sbox[best_sbox], np.arange(256, dtype=np.uint8)):
    st.error("Inverse S-box tidak konsisten dengan best S-box.")
    st.stop()

metric_values = best_result["metrics"]
metric_labels = [("NL", "Nonlinearity"), ("SAC", "SAC"), ("BIC_NL", "BIC-NL"),
                 ("BIC_SAC", "BIC-SAC"), ("LAP", "LAP"), ("DAP", "DAP")]
hardware = config.get("hardware", {})
gpu_completed = bool(config.get("catboost_gpu_run_completed", False))

if gpu_completed:
    gpu_name = hardware.get("gpu_name", "GPU tidak tercatat")
    st.success(f"CatBoost GPU training tercatat selesai pada: {gpu_name}")
else:
    st.warning(
        "Paket ini berisi snapshot hasil sebelumnya. Jalankan notebook Colab versi GPU, "
        "pastikan GPU smoke test berhasil, lalu gunakan ZIP yang dibuat pada akhir notebook "
        "untuk memperoleh model .cbm hasil training GPU."
    )

page1, page2, page3, page4 = st.tabs([
    "Perbandingan metrik", "Tabel S-box", "Demo enkripsi", "Metodologi & artefak"
])

with page1:
    st.subheader("Metrik S-box terpilih")
    cols = st.columns(6)
    for col, (key, label) in zip(cols, metric_labels):
        value = metric_values[key]
        shown = f"{value:.6f}" if key in ("SAC", "BIC_SAC", "LAP", "DAP") else f"{value:.0f}"
        col.metric(label, shown)
    st.dataframe(comparison, use_container_width=True, hide_index=True)
    st.caption(
        "NL dihitung dari seluruh 255 kombinasi Boolean keluaran nonzero. "
        "Ketiga S-box dinilai ulang menggunakan evaluator dan definisi metrik yang sama."
    )
    st.markdown("**Status validasi**")
    v1, v2, v3 = st.columns(3)
    v1.metric("Balanced", "Lolos" if metric_values.get("balanced") else "Tidak")
    v2.metric("Bijective", "Lolos" if metric_values.get("bijective") else "Tidak")
    v3.metric("Fitness", f"{best_result['fitness_score_0_100_equal_weights']:.4f}/100")

with page2:
    col_a, col_b = st.columns(2)
    labels = [f"{i:X}" for i in range(16)]
    with col_a:
        st.subheader("Best S-box (hex, 16×16)")
        table = pd.DataFrame(
            [[f"{v:02X}" for v in row] for row in best_sbox.reshape(16, 16)],
            index=labels, columns=labels
        )
        st.dataframe(table, use_container_width=True)
    with col_b:
        st.subheader("Inverse S-box (hex, 16×16)")
        inverse_table = pd.DataFrame(
            [[f"{v:02X}" for v in row] for row in inverse_sbox.reshape(16, 16)],
            index=labels, columns=labels
        )
        st.dataframe(inverse_table, use_container_width=True)
    chart_path = CHART_DIR / "best_sbox_heatmap.png"
    if chart_path.exists():
        st.image(str(chart_path), caption="Heatmap best S-box")
    st.download_button(
        "Unduh best_sbox.json", data=json.dumps(best_sbox.astype(int).tolist(), indent=2),
        file_name="best_sbox.json", mime="application/json"
    )
    st.download_button(
        "Unduh inverse_sbox.json", data=json.dumps(inverse_sbox.astype(int).tolist(), indent=2),
        file_name="inverse_sbox.json", mime="application/json"
    )

with page3:
    st.subheader("Enkripsi dan dekripsi gambar dengan AES-128 custom S-box (CBC)")
    st.warning(
        "Demo akademik: mode CBC ini tidak menyediakan autentikasi/integrity tag. "
        "Jangan gunakan untuk data sensitif atau produksi."
    )
    demo_chart = CHART_DIR / "image_encryption_demo.png"
    if demo_chart.exists():
        st.image(str(demo_chart), caption="Demo gambar sintetis dan histogram")
    em = st.columns(4)
    em[0].metric("Entropy plain", f"{image_metrics['plain_entropy']:.4f}")
    em[1].metric("Entropy cipher preview", f"{image_metrics['cipher_preview_entropy']:.4f}")
    em[2].metric("NPCR", f"{image_metrics['npcr_percent']:.4f}%")
    em[3].metric("UACI", f"{image_metrics['uaci_percent']:.4f}%")
    st.caption(
        "NPCR/UACI dihitung pada uji diferensial memakai key dan IV yang sama. "
        "Enkripsi unggahan memakai IV acak baru."
    )

    uploaded = st.file_uploader("Pilih gambar PNG/JPG", type=["png", "jpg", "jpeg"])
    key_text = st.text_input("Kunci AES-128 (harus tepat 16 byte UTF-8)", value="KriptografiUAS26", max_chars=32)
    if uploaded is not None:
        try:
            key_bytes = key_text.encode("utf-8")
            if len(key_bytes) != 16:
                st.error(f"Kunci saat ini berukuran {len(key_bytes)} byte. Masukkan tepat 16 byte UTF-8.")
            elif st.button("Enkripsi dan uji dekripsi", type="primary"):
                image = Image.open(uploaded).convert("RGB")
                arr = np.asarray(image, dtype=np.uint8)
                iv = secrets.token_bytes(16)
                plain_bytes = arr.tobytes()
                cipher_bytes = aes_mod.aes_cbc_encrypt(plain_bytes, key_bytes, iv, best_sbox)
                restored = aes_mod.aes_cbc_decrypt(cipher_bytes, key_bytes, iv, best_sbox, inverse_sbox)
                is_lossless = restored == plain_bytes
                preview = np.frombuffer(cipher_bytes[:arr.size], dtype=np.uint8).reshape(arr.shape)
                restored_image = np.frombuffer(restored, dtype=np.uint8).reshape(arr.shape)
                c1, c2, c3 = st.columns(3)
                c1.image(arr, caption="Gambar asli", use_container_width=True)
                c2.image(
                    preview,
                    caption="Preview byte ciphertext (bukan file gambar terenkripsi)",
                    use_container_width=True,
                )
                c3.image(
                    restored_image,
                    caption=f"Hasil dekripsi | identik: {is_lossless}",
                    use_container_width=True,
                )
                st.success(
                    "Dekripsi identik dengan plaintext."
                    if is_lossless
                    else "Peringatan: hasil dekripsi tidak identik."
                )
                encrypted_bundle = b"SBX1" + iv + cipher_bytes
                st.download_button(
                    "Unduh ciphertext (.sbx)", data=encrypted_bundle,
                    file_name="encrypted_image.sbx", mime="application/octet-stream"
                )
        except Exception as exc:
            st.exception(exc)

with page4:
    st.subheader("Metodologi dan perangkat komputasi")
    st.write("**ABC search:** CPU dengan Numba JIT.")
    st.write("**Evaluator enam metrik:** CPU dengan Numba JIT.")
    st.write("**CatBoost training:** GPU (`task_type='GPU'`, `devices='0'`).")
    if gpu_completed:
        st.success(f"GPU yang tercatat: {hardware.get('gpu_name', 'tidak tersedia')}")
        model_files = sorted(MODEL_DIR.glob("catboost_seed_*.cbm"))
        st.metric("Model CatBoost GPU tersimpan", f"{len(model_files)} file")
        manifest_path = MODEL_DIR / "gpu_training_manifest.json"
        if manifest_path.exists():
            with open(manifest_path, encoding="utf-8") as f:
                st.json(json.load(f))
    else:
        st.warning(
            "Belum ada model GPU di snapshot ini. Jalankan seluruh notebook "
            "di Colab dengan GPU; model dan ZIP final akan dibuat pada cell terakhir."
        )
    st.markdown("**Parameter eksperimen yang tercatat**")
    st.json({
        "method": config.get("method"),
        "seed_list": config.get("seed_list"),
        "best_params": config.get("best_params"),
        "metric_weights": config.get("metric_weights"),
        "metric_targets": config.get("metric_targets"),
        "hardware": hardware,
    })

st.divider()
st.caption(
    "Hybrid: ABC awal → CatBoost GPU mengusulkan kandidat → ABC refinement. "
    "Fitness ditentukan oleh evaluasi kriptografi eksak."
)
