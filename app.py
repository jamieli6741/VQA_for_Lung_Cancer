import streamlit as st
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForQuestionAnswering
import time
import logging
import numpy as np
import io

# DICOM支持
try:
    import pydicom

    DICOM_AVAILABLE = True
except ImportError:
    DICOM_AVAILABLE = False
    st.warning("⚠️ pydicom未安装，无法处理DICOM文件。运行: pip install pydicom")

# 配置日志以减少不必要的警告
logging.getLogger("transformers").setLevel(logging.ERROR)

# set page configuration
st.set_page_config(
    page_title="肺癌诊断VQA系统 - BLIP",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# define CSS styles
st.markdown("""
    <style>
    .main {
        padding-top: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        border-radius: 5px;
        border: none;
        padding: 0.5rem 1rem;
        transition: background-color 0.3s;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    .medical-button>button {
        background-color: #007bff;
        color: white;
    }
    .medical-button>button:hover {
        background-color: #0056b3;
    }
    .answer-box {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        margin-top: 1rem;
        border-left: 4px solid #4CAF50;
    }
    .medical-warning {
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .question-category {
        background-color: #e9ecef;
        padding: 0.5rem;
        border-radius: 5px;
        margin: 0.5rem 0;
        font-weight: bold;
    }
    .dicom-info {
        background-color: #e3f2fd;
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
        border-left: 4px solid #2196f3;
    }
    </style>
""", unsafe_allow_html=True)


def load_dicom_image(uploaded_file):
    """
    加载DICOM文件并转换为PIL图像
    """
    try:
        # 读取文件内容
        file_content = uploaded_file.read()

        # 使用pydicom读取DICOM
        dicom_data = pydicom.dcmread(io.BytesIO(file_content))

        # 获取像素数据
        pixel_array = dicom_data.pixel_array

        # 处理不同的像素数据格式
        if len(pixel_array.shape) == 2:
            # 灰度图像
            # 标准化到0-255范围
            pixel_array = pixel_array.astype(np.float64)

            # 处理窗宽窗位（如果有的话）
            if hasattr(dicom_data, 'WindowCenter') and hasattr(dicom_data, 'WindowWidth'):
                window_center = -600  # 肺窗中心
                window_width = 1500  # 肺窗宽度
                img_min = window_center - window_width / 2
                img_max = window_center + window_width / 2
                pixel_array = np.clip(pixel_array, img_min, img_max)
                pixel_array = ((pixel_array - img_min) / (img_max - img_min) * 255).astype(np.uint8)
            else:
                # 简单的最小-最大标准化
                pixel_array = ((pixel_array - pixel_array.min()) /
                               (pixel_array.max() - pixel_array.min()) * 255).astype(np.uint8)

            # 转换为RGB
            rgb_array = np.stack([pixel_array] * 3, axis=-1)

        else:
            # 彩色图像（不常见）
            rgb_array = pixel_array

        # 转换为PIL图像
        pil_image = Image.fromarray(rgb_array)

        # 获取DICOM元数据
        metadata = {
            'PatientID': getattr(dicom_data, 'PatientID', 'Unknown'),
            'StudyDate': getattr(dicom_data, 'StudyDate', 'Unknown'),
            'Modality': getattr(dicom_data, 'Modality', 'Unknown'),
            'ImageSize': f"{dicom_data.Rows}x{dicom_data.Columns}",
            'SliceThickness': getattr(dicom_data, 'SliceThickness', 'Unknown'),
            'KVP': getattr(dicom_data, 'KVP', 'Unknown'),
        }

        return pil_image, metadata

    except Exception as e:
        raise Exception(f"DICOM文件处理失败: {str(e)}")


def load_regular_image(uploaded_file):
    """
    加载常规图像文件
    """
    try:
        image = Image.open(uploaded_file).convert('RGB')
        metadata = {
            'Format': image.format,
            'Mode': image.mode,
            'Size': f"{image.size[0]}x{image.size[1]}",
            'FileSize': f"{uploaded_file.size / 1024:.1f} KB"
        }
        return image, metadata
    except Exception as e:
        raise Exception(f"图像文件处理失败: {str(e)}")


# 医学VQA专用问题库
MEDICAL_QUESTIONS = {
    "结节检测": [
        "Are there any pulmonary nodules visible in this CT scan?",
        "Can you identify any suspicious masses or lesions?",
        "What is the size and location of any detected nodules?",
        "Are there multiple nodules present?"
    ],
    "癌症评估": [
        "Is there evidence of malignancy in this scan?",
        "What are the characteristics of any suspicious findings?",
        "Are there signs of metastasis?",
        "What is the likelihood of cancer based on this image?"
    ],
    "解剖分析": [
        "Which lung segments are affected?",
        "What is the condition of the surrounding tissue?",
        "Are there any pleural abnormalities?",
        "Is there any mediastinal involvement?"
    ],
    "影像质量": [
        "What is the quality of this CT scan?",
        "Are there any artifacts in the image?",
        "Is the image suitable for diagnosis?",
        "What anatomical structures are clearly visible?"
    ]
}

st.title("🫁 肺癌诊断VQA系统")
st.markdown("基于BLIP模型的医学影像问答系统 - 支持DICOM和常规图像格式")

# 医学免责声明
st.markdown("""
<div class="medical-warning">
⚠️ <strong>医学免责声明:</strong> 本系统仅供研究和教育用途。AI生成的诊断建议不能替代专业医疗诊断，请务必咨询合格的医疗专业人员。
</div>
""", unsafe_allow_html=True)

# 初始化session state
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
    st.session_state.processor = None
    st.session_state.model = None
if 'selected_question' not in st.session_state:
    st.session_state.selected_question = ""
if 'question_history' not in st.session_state:
    st.session_state.question_history = []


@st.cache_resource
def load_model():
    """Load BLIP model (cached to avoid reloading)"""
    with st.spinner("正在加载BLIP模型，首次运行可能需要几分钟下载模型..."):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        try:
            processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
            model = BlipForQuestionAnswering.from_pretrained(
                "Salesforce/blip-vqa-base",
                torch_dtype=torch.float16 if device.type == "cuda" else torch.float32
            ).to(device)
            model.eval()

            return processor, model, device
        except Exception as e:
            st.error(f"模型加载失败: {e}")
            return None, None, None


# load model
if not st.session_state.model_loaded:
    try:
        processor, model, device = load_model()
        if processor is not None:
            st.session_state.processor = processor
            st.session_state.model = model
            st.session_state.device = device
            st.session_state.model_loaded = True
            st.success("✅ 模型加载成功!")
        else:
            st.error("❌ 模型加载失败，请检查网络连接")
            st.stop()
    except Exception as e:
        st.error(f"❌ 模型初始化失败: {str(e)}")
        st.stop()

# 创建主要布局
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📷 上传医学影像")

    # 显示支持的格式
    if DICOM_AVAILABLE:
        supported_formats = "DICOM (.dcm), JPEG, PNG, BMP, TIFF等"
        file_types = ['jpg', 'jpeg', 'png', 'bmp', 'webp', 'tiff', 'dcm']
    else:
        supported_formats = "JPEG, PNG, BMP, TIFF等（需要安装pydicom支持DICOM）"
        file_types = ['jpg', 'jpeg', 'png', 'bmp', 'webp', 'tiff']

    uploaded_file = st.file_uploader(
        "选择CT扫描图像",
        type=file_types,
        help=f"支持格式: {supported_formats}"
    )

    if uploaded_file is not None:
        try:
            # 检查文件类型并相应处理
            file_extension = uploaded_file.name.lower().split('.')[-1]

            if file_extension == 'dcm':
                if not DICOM_AVAILABLE:
                    st.error("❌ 无法处理DICOM文件，请安装pydicom: pip install pydicom")
                else:
                    with st.spinner("正在处理DICOM文件..."):
                        image, metadata = load_dicom_image(uploaded_file)

                        st.image(image, caption=f"DICOM图像: {uploaded_file.name}", use_container_width=True)

                        # 显示DICOM元数据
                        st.markdown('<div class="dicom-info">', unsafe_allow_html=True)
                        st.markdown("**🔬 DICOM元数据:**")
                        col_meta1, col_meta2 = st.columns(2)
                        with col_meta1:
                            st.write(f"📋 患者ID: {metadata.get('PatientID', 'N/A')}")
                            st.write(f"📅 检查日期: {metadata.get('StudyDate', 'N/A')}")
                            st.write(f"🏥 检查方式: {metadata.get('Modality', 'N/A')}")
                        with col_meta2:
                            st.write(f"📐 图像尺寸: {metadata.get('ImageSize', 'N/A')}")
                            st.write(f"📏 层厚: {metadata.get('SliceThickness', 'N/A')} mm")
                            st.write(f"⚡ 管电压: {metadata.get('KVP', 'N/A')} kV")
                        st.markdown('</div>', unsafe_allow_html=True)

                        # 保存到session state
                        st.session_state.current_image = image
                        st.session_state.image_metadata = metadata
            else:
                # 处理常规图像文件
                image, metadata = load_regular_image(uploaded_file)
                st.image(image, caption=f"上传的图像: {uploaded_file.name}", use_container_width=True)

                # 显示图像信息
                st.info(
                    f"📊 图像信息: {metadata.get('Size', 'N/A')} | 格式: {metadata.get('Format', 'N/A')} | 大小: {metadata.get('FileSize', 'N/A')}")

                # 保存到session state
                st.session_state.current_image = image
                st.session_state.image_metadata = metadata

        except Exception as e:
            st.error(f"图像处理失败: {e}")
            st.info("💡 提示: 如果是DICOM文件，请确保安装了pydicom库")

with col2:
    st.subheader("❓ 医学问诊")

    # 选择问题类别
    question_category = st.selectbox(
        "选择问题类别:",
        ["自定义问题"] + list(MEDICAL_QUESTIONS.keys())
    )

    if question_category != "自定义问题":
        st.markdown(f'<div class="question-category">📋 {question_category}</div>', unsafe_allow_html=True)

        # 显示该类别的预定义问题
        questions = MEDICAL_QUESTIONS[question_category]
        for i, q in enumerate(questions):
            if st.button(f"{i + 1}. {q[:50]}{'...' if len(q) > 50 else ''}", key=f"med_q_{question_category}_{i}"):
                st.session_state.selected_question = q

    # 自定义问题输入
    custom_question = st.text_area(
        "输入自定义问题:",
        placeholder="例如: 这张CT扫描中是否有肺结节？结节的大小和位置如何？",
        height=100,
        help="您可以询问关于影像内容的任何问题"
    )

    # 确定最终问题
    if st.session_state.selected_question and not custom_question:
        question = st.session_state.selected_question
        st.info(f"📝 使用预设问题: {question}")
    elif custom_question:
        question = custom_question
        st.session_state.selected_question = ""  # 清除预设问题
    else:
        question = ""

# 侧边栏配置
with st.sidebar:
    st.header("⚙️ 模型配置")

    # 生成参数设置
    max_length = st.slider("答案最大长度", 20, 100, 50)
    num_beams = st.slider("Beam搜索数量", 1, 8, 3)

    st.markdown("---")

    st.header("📊 系统状态")
    if st.session_state.model_loaded:
        st.success(f"🖥️ 计算设备: {st.session_state.device}")
        st.success("✅ 模型状态: 已加载")

        if torch.cuda.is_available():
            gpu_memory = torch.cuda.get_device_properties(0).total_memory // 1024 ** 3
            st.info(f"🎮 GPU显存: {gpu_memory} GB")
    else:
        st.error("❌ 模型状态: 未加载")

    # DICOM支持状态
    if DICOM_AVAILABLE:
        st.success("✅ DICOM支持: 已启用")
    else:
        st.warning("⚠️ DICOM支持: 未安装pydicom")
        if st.button("📦 安装pydicom"):
            st.code("pip install pydicom")

    st.markdown("---")

    st.header("📚 使用指南")
    st.markdown("""
    **医学VQA最佳实践:**
    1. 上传清晰的CT扫描图像
    2. 支持DICOM (.dcm)和常规图像格式
    3. 使用具体、专业的医学术语
    4. 一次询问一个具体问题
    5. 结合多个角度分析结果
    6. 始终寻求专业医生确认
    """)

    # 问题历史
    if st.session_state.question_history:
        st.markdown("---")
        st.header("📝 问题历史")
        for i, (q, a, timestamp) in enumerate(st.session_state.question_history[-3:]):  # 显示最近3个
            with st.expander(f"Q{i + 1}: {q[:30]}..."):
                st.write(f"**问题:** {q}")
                st.write(f"**回答:** {a}")
                st.write(f"**时间:** {timestamp}")

st.markdown("---")

# 主要分析按钮
analyze_col1, analyze_col2, analyze_col3 = st.columns([1, 2, 1])

with analyze_col2:
    if st.button("🔍 开始分析", type="primary", disabled=not uploaded_file or not question):
        if uploaded_file and question:
            with st.spinner("🧠 AI正在分析影像..."):
                try:
                    # 预处理输入
                    inputs = st.session_state.processor(
                        st.session_state.current_image,
                        question,
                        return_tensors="pt"
                    ).to(st.session_state.device)

                    # 生成答案
                    start_time = time.time()
                    with torch.no_grad():
                        outputs = st.session_state.model.generate(
                            **inputs,
                            max_length=max_length,
                            num_beams=num_beams,
                            early_stopping=True,
                            do_sample=False
                        )

                    # 解码答案
                    answer = st.session_state.processor.decode(outputs[0], skip_special_tokens=True)
                    processing_time = time.time() - start_time

                    # 显示结果
                    st.markdown("### 🩺 诊断结果")
                    st.markdown(f'<div class="answer-box"><strong>回答:</strong> {answer}</div>',
                                unsafe_allow_html=True)

                    # 保存到历史记录
                    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                    st.session_state.question_history.append((question, answer, timestamp))

                    # 详细信息
                    with st.expander("📋 详细信息"):
                        st.write(f"**问题:** {question}")
                        st.write(f"**回答:** {answer}")
                        st.write(f"**处理时间:** {processing_time:.2f} 秒")
                        st.write(f"**计算设备:** {st.session_state.device}")
                        st.write(f"**模型参数:** max_length={max_length}, num_beams={num_beams}")
                        st.write(f"**分析时间:** {timestamp}")
                        if hasattr(st.session_state, 'image_metadata'):
                            st.write("**图像元数据:**", st.session_state.image_metadata)

                    # 建议后续问题
                    st.markdown("### 💡 建议后续问题")
                    if "nodule" in answer.lower() or "mass" in answer.lower():
                        suggested_questions = [
                            "What is the size of the detected nodule?",
                            "Is the nodule solid or ground-glass?",
                            "Are there any calcifications present?"
                        ]
                    elif "normal" in answer.lower():
                        suggested_questions = [
                            "Are all lung fields clear?",
                            "Is the mediastinum normal?",
                            "Are there any subtle abnormalities?"
                        ]
                    else:
                        suggested_questions = [
                            "Can you describe the location more specifically?",
                            "What are the imaging characteristics?",
                            "Is follow-up recommended?"
                        ]

                    for i, sq in enumerate(suggested_questions):
                        if st.button(f"🔄 {sq}", key=f"suggest_{i}"):
                            st.session_state.selected_question = sq
                            st.rerun()

                except Exception as e:
                    st.error(f"❌ 分析过程中出现错误: {str(e)}")
                    st.info("建议: 请检查图像格式和问题输入，或尝试重新加载模型")
        else:
            st.warning("⚠️ 请上传图像并输入问题")

# 页脚
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: #666;'>
        <p>🔬 肺癌诊断VQA系统 | 基于BLIP模型 | 支持DICOM格式</p>
        <p>⚠️ 仅供研究和教育用途 | 不可替代专业医疗诊断</p>
    </div>
    """,
    unsafe_allow_html=True
)