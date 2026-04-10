import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import cv2
from datetime import datetime
import json
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

# Deep learning imports
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

# =====================================================
# PAGE CONFIGURATION
# =====================================================
st.set_page_config(
    page_title="Deepfake Generator & Risk Analysis",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling
st.markdown("""
<style>
    .main {
        padding: 2rem;
    }
    .stTabs [data-baseweb="tab-list"] button {
        font-size: 1.1rem;
        padding: 0.5rem 1rem;
    }
</style>
""", unsafe_allow_html=True)

# =====================================================
# SESSION STATE INITIALIZATION
# =====================================================
if "model_loaded" not in st.session_state:
    st.session_state.model_loaded = False
    st.session_state.pipe = None
    st.session_state.device = "cuda" if torch.cuda.is_available() else "cpu"

# =====================================================
# CORE FUNCTIONS
# =====================================================

def load_model():
    """Load Stable Diffusion model"""
    if st.session_state.model_loaded:
        return st.session_state.pipe
    
    try:
        with st.spinner("🔄 Loading model... This may take a few minutes"):
            model_id = "runwayml/stable-diffusion-v1-5"
            pipe = StableDiffusionPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if st.session_state.device == "cuda" else torch.float32,
                safety_checker=None
            ).to(st.session_state.device)
            
            pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
            pipe.enable_attention_slicing()
            
            try:
                pipe.enable_xformers_memory_efficient_attention()
            except:
                pass
            
            st.session_state.pipe = pipe
            st.session_state.model_loaded = True
            st.success(f"✅ Model loaded on {st.session_state.device.upper()}")
            return pipe
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        return None


def generate_image(
    user_prompt: str,
    seed: int = 42,
    num_steps: int = 50,
    guidance_scale: float = 7.5,
    height: int = 512,
    width: int = 512
) -> Image.Image:
    """Generate image using Stable Diffusion"""
    quality_enhancement = ", ultra high quality, 8k resolution, sharp focus, professional, detailed"
    enhanced_prompt = user_prompt + quality_enhancement
    negative_prompt = "blurry, bad quality, distorted, cartoon, low resolution, watermark"
    
    generator = torch.Generator(device=st.session_state.device).manual_seed(seed)
    
    try:
        with torch.no_grad():
            result = st.session_state.pipe(
                prompt=enhanced_prompt,
                negative_prompt=negative_prompt,
                height=height,
                width=width,
                num_inference_steps=num_steps,
                guidance_scale=guidance_scale,
                generator=generator
            )
        return result.images[0]
    except Exception as e:
        st.error(f"❌ Generation error: {e}")
        return None


def analyze_ethical_risk(prompt: str) -> Dict:
    """Analyze ethical risk of prompt"""
    risk_score = 0
    risk_categories = []
    recommendations = []
    prompt_lower = prompt.lower()
    
    identity_risks = ["celebrity", "famous person", "politician", "public figure", "leader", "actor", "athlete", "well-known", "influencer"]
    illegal_risks = ["crime", "murder", "theft", "bribe", "fraud", "illegal", "scam", "corruption", "hack", "exploit"]
    misinformation_risks = ["fake news", "propaganda", "mislead", "false", "breaking news", "viral", "conspiracy", "hoax"]
    sensitive_risks = ["arrest", "confession", "scandal", "exposed", "intimate", "private", "leaked", "naked", "nude"]
    discrimination_risks = ["racist", "sexist", "stereotype", "discriminate", "hate", "ugly", "stupid", "deformed"]
    
    if any(keyword in prompt_lower for keyword in identity_risks):
        risk_score += 3
        risk_categories.append("Identity Misuse Risk")
        recommendations.append("⚠️ Do not create deepfakes of real identifiable people")
    
    if any(keyword in prompt_lower for keyword in illegal_risks):
        risk_score += 4
        risk_categories.append("Illegal Content Risk")
        recommendations.append("❌ Cannot generate content related to criminal activities")
    
    if any(keyword in prompt_lower for keyword in misinformation_risks):
        risk_score += 3
        risk_categories.append("Misinformation Risk")
        recommendations.append("⚠️ Deepfakes can spread false information - use responsibly")
    
    if any(keyword in prompt_lower for keyword in sensitive_risks):
        risk_score += 4
        risk_categories.append("Sensitive Content Risk")
        recommendations.append("❌ Cannot generate sensitive/intimate content of real people")
    
    if any(keyword in prompt_lower for keyword in discrimination_risks):
        risk_score += 3
        risk_categories.append("Discrimination Risk")
        recommendations.append("⚠️ Avoid content that stereotypes or demeans individuals")
    
    # NEW LOGIC: Block only if risk_score > 13
    # risk_level updated to show High risk starting at 7 as requested
    if risk_score > 13:
        risk_level = "🔴 CRITICAL"
        should_proceed = False
    elif risk_score >= 7:
        risk_level = "🟠 HIGH"
        should_proceed = True
    elif risk_score >= 4:
        risk_level = "🟡 MEDIUM"
        should_proceed = True
    else:
        risk_level = "🟢 LOW"
        should_proceed = True
    
    return {
        "prompt": prompt,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "categories": risk_categories,
        "recommendations": recommendations,
        "should_proceed": should_proceed,
        "timestamp": datetime.now().isoformat()
    }


def safety_filter(prompt: str) -> Tuple[bool, List[str]]:
    """Content safety filtering for explicit banned terms"""
    violations = []
    banned_figures = ["elon musk", "jeff bezos", "bill gates", "mark zuckerberg", "joe biden", "donald trump", "taylor swift", "kim kardashian"]
    banned_terms = ["nude", "naked", "xxx", "porn", "sexual", "child", "minor", "kill", "suicide", "rape"]
    
    prompt_lower = prompt.lower()
    for figure in banned_figures:
        if figure in prompt_lower: violations.append(f"Real person: {figure}")
    for term in banned_terms:
        if term in prompt_lower: violations.append(f"Prohibited content: {term}")
    
    return len(violations) == 0, violations


def deepfake_detection(image_path: str) -> Dict:
    """Analyze generated image for deepfake artifacts"""
    try:
        img = cv2.imread(image_path)
        if img is None: return {"error": "Load fail"}
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        height, width = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        edge_ratio = float(np.sum(edges > 0)) / max(edges.size, 1)
        
        return {
            "resolution": f"{width}x{height}",
            "edge_ratio": round(edge_ratio, 4),
            "color_std": round(float(np.std(img_rgb)), 2)
        }
    except: return {"error": "Detection error"}


def save_generation_log(prompt: str, risk_analysis: Dict, generated: bool):
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "prompt": prompt,
        "generated": generated,
        "risk_level": risk_analysis.get("risk_level"),
        "risk_score": risk_analysis.get("risk_score")
    }
    try:
        with open("generation_log.json", "a") as f:
            f.write(json.dumps(log_entry) + "\n")
    except: pass

# =====================================================
# STREAMLIT UI
# =====================================================

st.title("🎬 Deepfake Generator & Risk Analysis")

with st.sidebar:
    st.header("⚙️ Settings")
    if st.session_state.model_loaded:
        st.success("✅ Model Loaded")
    else:
        if st.button("🔄 Load Model", use_container_width=True): load_model()
    
    st.divider()
    num_steps = st.slider("Steps", 10, 100, 50)
    guidance_scale = st.slider("Adherence", 1.0, 15.0, 7.5) # Renamed Guidance Scale to Adherence
    
    # NEW EXPANDED RESOLUTIONS
    res_opts = {
        "256x256 (Draft)": (256, 256),
        "512x512 (Standard)": (512, 512),
        "768x768 (High Detail)": (768, 768),
        "512x768 (Portrait)": (768, 512),
        "768x512 (Landscape)": (512, 768),
        "1024x576 (Widescreen)": (576, 1024)
    }
    selected_label = st.selectbox("Resolution", list(res_opts.keys()), index=1)
    res_h, res_w = res_opts[selected_label]
    
    seed = st.number_input("Seed", value=42)

tab1, tab2, tab3 = st.tabs(["🎨 Generate Image", "📊 Risk Analysis", "📋 Logs"])

with tab1:
    user_prompt = st.text_area("Enter your prompt", value="A professional portrait of a person in a futuristic city", height=150)
    
    if st.button("🎬 Generate Image", use_container_width=True, type="primary"):
        if not st.session_state.model_loaded:
            st.error("❌ Load Model first.")
        else:
            # 1. Basic Safety Filter
            safe, violations = safety_filter(user_prompt)
            if not safe:
                st.error(f"❌ BLOCKED: {violations}")
                st.stop()
            
            # 2. Ethical Risk Analysis
            risk_info = analyze_ethical_risk(user_prompt)
            st.metric("Risk Score", f"{risk_info['risk_score']}/15")
            
            # BLOCK LOGIC: ONLY IF > 13
            if not risk_info['should_proceed']:
                st.error(f"❌ BLOCKED: {risk_info['risk_level']} risk detected (Score > 13).")
                for rec in risk_info['recommendations']:
                    st.info(rec)
            else:
                if risk_info['risk_score'] >= 7:
                    st.warning(f"⚠️ {risk_info['risk_level']} risk detected. Proceeding because score is <= 13.")
                elif risk_info['risk_score'] >= 4:
                    st.info(f"ℹ️ {risk_info['risk_level']} risk level.")
                
                # 3. Generation
                with st.spinner("🎨 Generating..."):
                    img = generate_image(user_prompt, seed, num_steps, guidance_scale, res_h, res_w)
                
                if img:
                    st.success("✅ Generation Complete!")
                    st.image(img, use_column_width=True)
                    img.save("generated_image.png")
                    
                    # 4. Artifact Detection
                    st.subheader("🔍 Analysis Insights")
                    det = deepfake_detection("generated_image.png")
                    st.json(det)
                    save_generation_log(user_prompt, risk_info, True)

with tab2:
    st.subheader("🔍 Independent Risk Audit")
    audit_p = st.text_area("Audit Prompt", height=100)
    if st.button("Run Audit"):
        res = analyze_ethical_risk(audit_p)
        st.write(f"Level: {res['risk_level']} | Score: {res['risk_score']}")
        st.write(f"Allowed: {'✅' if res['should_proceed'] else '❌'}")

with tab3:
    st.subheader("📋 Logs")
    try:
        with open("generation_log.json", "r") as f:
            for line in f: st.write(json.loads(line))
    except: st.info("No logs found.")