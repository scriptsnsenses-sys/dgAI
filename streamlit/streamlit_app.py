import json

import requests
import streamlit as st

st.set_page_config(
    page_title="dgAI · Converse",
    page_icon="✦",
    layout="centered",
)

st.markdown(
    """
    <style>
      :root { color-scheme: light; }
      .stApp {
        background:
          radial-gradient(ellipse at 12% 0%, rgba(79,91,213,.12), transparent 38%),
          radial-gradient(ellipse at 92% 8%, rgba(139,92,246,.11), transparent 34%),
          #f7f7f5;
      }
      [data-testid="stHeader"] { background: transparent; }
      .block-container { max-width: 860px; padding-top: 3rem; padding-bottom: 7rem; }
      .brand {
        color: #141416; font-size: 2rem; font-weight: 760; letter-spacing: -.06em;
        margin: 0;
      }
      .brand span {
        background: linear-gradient(110deg, #4f5bd5, #8b5cf6 55%, #06b6d4);
        background-clip: text; -webkit-background-clip: text; color: transparent;
      }
      .subtitle { color: #747681; margin: .2rem 0 2rem; }
      [data-testid="stChatMessage"] {
        border: 1px solid rgba(32,34,45,.06); border-radius: 18px;
        background: rgba(255,255,255,.72); box-shadow: 0 8px 26px rgba(24,25,40,.035);
        padding: 1rem 1.15rem;
      }
      [data-testid="stChatInput"] {
        border-color: rgba(79,91,213,.24); border-radius: 18px;
        box-shadow: 0 10px 32px rgba(50,53,90,.08);
      }
      div[data-testid="stSidebar"] { background: rgba(255,255,255,.72); }
      .stButton button {
        border-radius: 11px; border-color: rgba(79,91,213,.2);
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def stream_completion(
    backend_url: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
):
    with requests.post(
        f"{backend_url}/v1/chat/completions",
        json={
            "model": "converse-1.3",
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        },
        stream=True,
        timeout=(15, 600),
    ) as response:
        if not response.ok:
            try:
                details = response.json().get("error", {}).get("message", response.text)
            except (ValueError, AttributeError):
                details = response.text
            raise RuntimeError(f"Backend returned HTTP {response.status_code}: {details}")

        response.encoding = "utf-8"
        for line in response.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                event = json.loads(payload)
            except json.JSONDecodeError as exc:
                raise RuntimeError("The backend returned an invalid streaming response.") from exc
            if "error" in event:
                raise RuntimeError(event["error"].get("message", "The model stream failed."))
            choices = event.get("choices", [])
            if choices:
                text = choices[0].get("delta", {}).get("content")
                if text:
                    yield text


with st.sidebar:
    st.markdown("### ✦ dgAI")
    st.caption("Converse 1.3 · hosted chat")
    st.divider()
    backend_url = st.text_input(
        "Model API URL",
        value=st.session_state.get("backend_url", ""),
        placeholder="https://your-service.onrender.com",
        help="URL of your running Converse API service. Do not include a trailing slash.",
        key="backend_url",
    ).strip().rstrip("/")
    temperature = st.slider("Creativity", min_value=0.0, max_value=2.0, value=0.7, step=0.1)
    max_tokens = st.slider("Response length", min_value=64, max_value=2048, value=512, step=64)
    if st.button("New chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    if st.button("Check backend", use_container_width=True, disabled=not backend_url):
        try:
            health = requests.get(f"{backend_url}/health?format=json", timeout=15)
            health.raise_for_status()
            details = health.json()
            if details.get("status") == "ready":
                st.success("Converse is ready.")
            else:
                st.info(f"Model phase: {details.get('phase', 'unknown')}.")
        except requests.RequestException as exc:
            st.error(f"Could not reach the backend: {exc}")

if "messages" not in st.session_state:
    st.session_state.messages = []

st.markdown('<p class="brand">dgAI <span>Converse</span></p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">A thoughtful space to think, make, and explore.</p>', unsafe_allow_html=True)

if not backend_url:
    st.info("Add your deployed Converse API URL in the sidebar to start chatting.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Message Converse…", disabled=not backend_url)
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(
                stream_completion(
                    backend_url,
                    st.session_state.messages,
                    max_tokens,
                    temperature,
                )
            )
        except (requests.RequestException, RuntimeError) as exc:
            st.error(str(exc))
        else:
            st.session_state.messages.append({"role": "assistant", "content": answer})
