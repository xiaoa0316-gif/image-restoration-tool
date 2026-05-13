import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io
import torch
from realesrgan import RealESRGANer
from gfpgan import GFPGANer
import basicsr.archs.rrdbnet_arch as rrdbnet
from basicsr.utils import img2tensor, tensor2img
import tempfile
import os

# Page config
st.set_page_config(page_title="高清材质修复工具", page_icon="🖼️", layout="wide")

# Title
st.title("🖼️ 高清材质修复工具")
st.markdown("**专为汽车配件设计师打造的无损高清放大修复工具**")
st.markdown("支持材质细节还原：车内皮革/金属/玻璃/屏幕/人物")

# Sidebar for settings
st.sidebar.header("修复设置")

# Material selection
material_type = st.sidebar.selectbox(
    "选择材质类型",
    ["自动识别", "车内皮革", "金属表面", "玻璃/屏幕", "人物面部", "通用材质"],
    help="选择图片主要材质类型，影响修复策略"
)

# Upscale factor
upscale_factor = st.sidebar.slider(
    "放大倍数",
    min_value=2,
    max_value=4,
    value=2,
    help="2x-4x放大，建议2x保持质量"
)

# Enhancement strength
enhance_strength = st.sidebar.slider(
    "细节增强强度",
    min_value=0.1,
    max_value=1.0,
    value=0.7,
    help="0.1-1.0，越高细节越强但可能过锐"
)

# File uploader
uploaded_file = st.file_uploader(
    "上传图片",
    type=["png", "jpg", "jpeg", "bmp"],
    help="支持PNG/JPG格式，建议分辨率不低于512x512"
)

# Initialize models (cached)
@st.cache_resource
def load_models():
    """Load AI models for restoration"""
    try:
        # Real-ESRGAN for general upscaling
        model = rrdbnet.RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
        upsampler = RealESRGANer(
            scale=4,
            model_path=None,  # Will use default model
            model=model,
            tile=0,
            tile_pad=10,
            pre_pad=0,
            half=True if torch.cuda.is_available() else False
        )

        # GFPGAN for face restoration
        gfpgan_model = GFPGANer(
            model_path=None,  # Will use default model
            upscale=upscale_factor,
            arch='clean',
            channel_multiplier=2,
            bg_upsampler=upsampler
        )

        return upsampler, gfpgan_model
    except Exception as e:
        st.error(f"模型加载失败: {str(e)}")
        return None, None

# Load models
upsampler, gfpgan_model = load_models()

def process_image(image, material_type, upscale_factor, enhance_strength):
    """Process image based on material type"""
    try:
        # Convert PIL to numpy
        img_np = np.array(image)

        # Convert RGB to BGR for OpenCV
        if len(img_np.shape) == 3 and img_np.shape[2] == 3:
            img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        else:
            img_bgr = img_np

        processed_img = img_bgr.copy()

        # Apply different processing based on material type
        if material_type == "人物面部":
            # Use GFPGAN for face restoration
            if gfpgan_model:
                _, _, processed_img = gfpgan_model.enhance(
                    processed_img,
                    has_aligned=False,
                    only_center_face=False,
                    paste_back=True
                )
        else:
            # Use Real-ESRGAN for general upscaling
            if upsampler:
                processed_img, _ = upsampler.enhance(processed_img, outscale=upscale_factor)

        # Additional enhancement based on material type
        if material_type == "车内皮革":
            # Enhance texture details
            processed_img = cv2.detailEnhance(processed_img, sigma_s=10, sigma_r=0.15 * enhance_strength)
        elif material_type == "金属表面":
            # Enhance metallic shine
            processed_img = cv2.convertScaleAbs(processed_img, alpha=1.1, beta=10 * enhance_strength)
        elif material_type == "玻璃/屏幕":
            # Reduce glare, enhance clarity
            processed_img = cv2.bilateralFilter(processed_img, 9, 75 * enhance_strength, 75 * enhance_strength)

        # Convert back to RGB
        if len(processed_img.shape) == 3:
            processed_img = cv2.cvtColor(processed_img, cv2.COLOR_BGR2RGB)

        return processed_img

    except Exception as e:
        st.error(f"处理失败: {str(e)}")
        return None

# Main processing
if uploaded_file is not None:
    # Display original image
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("原图")
        image = Image.open(uploaded_file)
        st.image(image, use_column_width=True)
        st.write(f"尺寸: {image.size[0]} x {image.size[1]}")

    # Process button
    if st.button("开始修复", type="primary"):
        with st.spinner("正在处理中... 请稍等"):
            processed_img = process_image(image, material_type, upscale_factor, enhance_strength)

            if processed_img is not None:
                with col2:
                    st.subheader("修复后")
                    st.image(processed_img, use_column_width=True)
                    st.write(f"尺寸: {processed_img.shape[1]} x {processed_img.shape[0]}")

                    # Download button
                    processed_pil = Image.fromarray(processed_img)
                    buf = io.BytesIO()
                    processed_pil.save(buf, format="PNG")
                    buf.seek(0)

                    st.download_button(
                        label="下载高清图片",
                        data=buf,
                        file_name="restored_image.png",
                        mime="image/png",
                        key="download"
                    )

                    st.success("修复完成！下载高清版本。")

# Footer
st.markdown("---")
st.markdown("**使用提示：**")
st.markdown("- 上传高清原图效果最佳")
st.markdown("- 不同材质类型有针对性优化")
st.markdown("- 放大倍数建议2x，过高可能失真")
st.markdown("- 处理时间视图片大小而定")

# Hide Streamlit footer
hide_streamlit_style = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
</style>
"""
st.markdown(hide_streamlit_style, unsafe_allow_html=True)