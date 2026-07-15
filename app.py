import streamlit as st
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cellpose import models
from skimage.measure import regionprops
from PIL import Image
import pandas as pd
import io as pyio
from huggingface_hub import hf_hub_download

st.set_page_config(page_title="SEM 나노입자 분석기", layout="wide")
st.title("SEM 나노입자 크기 분석기")
st.write("SEM 이미지를 올리고 스케일바 값을 입력하면 입자 크기 분포를 분석합니다.")

@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id="Myohan/sem-nanoparticle-cellpose",  # 본인 것으로 수정
        filename="sem_nanoparticle"
    )
    return models.CellposeModel(gpu=False, pretrained_model=model_path)
def detect_scalebar_px(arr):
    h, w = arr.shape
    row_mean = arr.mean(axis=1)
    bar_top = h
    for y in range(h-1, 0, -1):
        if row_mean[y] > 60:
            bar_top = y+1; break
    bar = arr[bar_top:, w//2:]
    top = (bar[0:3, :] > 180)
    cols = np.where(top.any(axis=0))[0]
    return (cols.max() - cols.min()) if len(cols) >= 2 else None

uploaded = st.file_uploader("SEM 이미지 업로드", type=["tif", "tiff", "png", "jpg"])
scale_um = st.number_input("스케일바 길이 (μm)", value=5.0, step=0.5,
                           help="이미지 스케일바에 적힌 값 (예: 5.00um → 5)")

if uploaded is not None:
    img = np.array(Image.open(uploaded).convert("L"))
    st.image(img, caption="업로드된 이미지", width=500)

    if st.button("분석 시작"):
        with st.spinner("분석 중... (CPU라 1~2분 걸릴 수 있어요)"):
            sb_px = detect_scalebar_px(img)
            if not sb_px:
                st.error("스케일바를 자동 검출하지 못했어요.")
            else:
                nm_per_px = (scale_um * 1000) / sb_px
                model = load_model()
                masks, _, _ = model.eval(img, channels=[0,0])
                n = int(masks.max())
                diameters = np.array([2*np.sqrt(p.area/np.pi)*nm_per_px
                                      for p in regionprops(masks)])

                col1, col2 = st.columns(2)
                with col1:
                    fig, ax = plt.subplots(figsize=(8,5))
                    ax.hist(diameters, bins=30, edgecolor='black', alpha=0.7)
                    ax.set_xlabel('Particle Diameter (nm)')
                    ax.set_ylabel('Count')
                    ax.set_title(f'Size Distribution (n={n})')
                    ax.axvline(diameters.mean(), color='red', linestyle='--',
                               label=f'Mean {diameters.mean():.1f} nm')
                    ax.legend()
                    st.pyplot(fig)

                with col2:
                    st.metric("검출된 입자", f"{n}개")
                    st.metric("평균 지름", f"{diameters.mean():.1f} nm")
                    st.metric("표준편차", f"{diameters.std():.1f} nm")
                    st.write(f"**스케일**: {sb_px}px = {scale_um}μm → {nm_per_px:.2f} nm/px")
                    st.write(f"**범위**: {diameters.min():.1f} ~ {diameters.max():.1f} nm")

                csv = pd.DataFrame({"diameter_nm": diameters}).to_csv(index=False)
                st.download_button("CSV 다운로드", csv, "particle_sizes.csv", "text/csv")
