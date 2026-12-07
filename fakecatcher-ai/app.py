import streamlit as st
from google import genai
from tavily import TavilyClient
from PIL import Image
import os
from dotenv import load_dotenv

# Load API keys from the .env file
load_dotenv()
GEMINI_KEY = os.getenv("GEMINI_API_KEY")
TAVILY_KEY = os.getenv("TAVILY_API_KEY")

# --- PAGE CONFIG ---
st.set_page_config(page_title="FakeCatcher AI", page_icon="🕵️‍♂️", layout="centered")

st.title("🕵️‍♂️ FakeCatcher AI")
st.subheader("Viral Message & Screenshot Fact-Checker")
st.markdown("Paste any viral message, news claim, or upload a screenshot—AI will verify it against live web sources to reveal the truth.")

# Check if API keys exist
if not GEMINI_KEY or not TAVILY_KEY:
    st.error("⚠️ `GEMINI_API_KEY` and `TAVILY_API_KEY` are missing in your `.env` file! Please add them first.")
    st.stop()

# Initialize AI and Search clients
ai_client = genai.Client(api_key=GEMINI_KEY)
tavily_client = TavilyClient(api_key=TAVILY_KEY)

# --- INPUT SECTION ---
tab1, tab2 = st.tabs(["💬 Viral Text / Claim", "📸 Screenshot / Image Check"])

user_text = ""
uploaded_img = None

with tab1:
    user_text = st.text_area(
        "Paste the viral forward or news claim here:",
        height=130,
        placeholder="Example: URGENT ALERT: The Reserve Bank of India (RBI) has officially announced that all ₹500 notes printed before 2020 will become invalid..."
    )

with tab2:
    uploaded_img = st.file_uploader("Upload a screenshot of a viral post or news headline", type=["png", "jpg", "jpeg", "webp"])
    if uploaded_img:
        image = Image.open(uploaded_img)
        st.image(image, caption="Uploaded Screenshot", use_container_width=True)

# --- FACT CHECK BUTTON ---
if st.button("🔍 Verify Truth Now", type="primary", use_container_width=True):
    if not user_text and not uploaded_img:
        st.warning("Please enter a text claim or upload a screenshot first!")
    else:
        try:
            with st.spinner("Step 1: Extracting claim and searching live web sources..."):
                # Extract core claim from image if uploaded
                if uploaded_img:
                    img = Image.open(uploaded_img)
                    extract_res = ai_client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=[img, "Extract the main factual claim or news headline from this image in 1-2 short sentences for web search."]
                    )
                    search_query = extract_res.text.strip()
                else:
                    search_query = user_text[:300]

                # Perform real-time web search using Tavily API
                search_results = tavily_client.search(query=search_query, search_depth="basic", max_results=4)
                
                context_text = ""
                sources = []
                for res in search_results.get("results", []):
                    context_text += f"- {res['title']}: {res['content']}\n"
                    sources.append(f"[{res['title']}]({res['url']})")

            with st.spinner("Step 2: Analyzing evidence with Gemini AI..."):
                fact_prompt = f"""
                You are FakeCatcher AI, an expert fact-checking assistant.
                Analyze the following viral claim against the real-time web search evidence provided below.
                
                Viral Claim: {search_query}
                Live Web Evidence:
                {context_text}
                
                Provide a clear, structured response in English with:
                1. **Verdict:** Choose one — ✅ **TRUE** | ❌ **FAKE** | ⚠️ **MISLEADING**
                2. **Reality Check:** Explain the actual facts in 3–4 concise bullet points.
                3. **Red Flags:** Point out signs of misinformation, emotional manipulation, fake urgency, or missing official sources.
                """
                
                contents_to_send = [fact_prompt]
                if uploaded_img:
                    contents_to_send.append(Image.open(uploaded_img))
                    
                final_res = ai_client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=contents_to_send
                )

            st.markdown("---")
            st.markdown(final_res.text)
            
            if sources:
                st.markdown("### 🔗 Verified Web Sources Checked:")
                for src in sources:
                    st.markdown(f"- {src}")

        except Exception as e:
            st.error(f"An error occurred: {e}")
