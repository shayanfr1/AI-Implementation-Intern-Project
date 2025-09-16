import os
from pathlib import Path
from typing import List

import pandas as pd
import streamlit as st

from src.model import AICopilotModel, IntentResult, load_kb_text

st.set_page_config(page_title="Blue Canary AI Copilot", page_icon="🪽", layout="wide")

APP_ROOT = Path(__file__).parent.resolve()
DATA_PATH = APP_ROOT / "data" / "tickets.csv"
KB_PATH = APP_ROOT / "kb" / "kb.md"

# -------------------- Helpers --------------------
def ensure_paths() -> None:
	(APP_ROOT / "data").mkdir(parents=True, exist_ok=True)
	(APP_ROOT / "kb").mkdir(parents=True, exist_ok=True)


def load_tickets(csv_path: Path) -> pd.DataFrame:
	if not csv_path.exists():
		return pd.DataFrame(columns=["ticket_id", "subject", "body", "priority", "tier"])
	try:
		df = pd.read_csv(csv_path)
		# enforce expected columns where possible
		for col in ["ticket_id", "subject", "body"]:
			if col not in df.columns:
				df[col] = ""
		return df
	except Exception:
		return pd.DataFrame(columns=["ticket_id", "subject", "body", "priority", "tier"])


# -------------------- UI --------------------
ensure_paths()
st.title("Blue Canary AI Copilot")
st.caption("Summarize tickets, classify intent, and draft replies with KB context")

# Sidebar: model info
with st.sidebar:
	st.markdown("**Model Settings**")
	has_openai = bool(os.getenv("OPENAI_API_KEY"))
	has_anthropic = bool(os.getenv("ANTHROPIC_API_KEY"))
	if has_openai:
		st.success("OpenAI enabled", icon="✅")
	if has_anthropic:
		st.success("Anthropic enabled", icon="✅")
	if not (has_openai or has_anthropic):
		st.info("No API keys found. Using local heuristic model.", icon="ℹ️")

	st.divider()
	st.markdown("**Data Sources**")
	st.write(f"Tickets: `{DATA_PATH}`")
	st.write(f"Knowledge base: `{KB_PATH}`")

# Load data
kb_text = load_kb_text(str(KB_PATH))
df = load_tickets(DATA_PATH)

if df.empty:
	st.warning("No tickets found. Please add `data/tickets.csv`.")
else:
	# Ticket selection
	selection_options: List[str] = []
	for _, row in df.iterrows():
		label = f"#{row.get('ticket_id', '')} — {str(row.get('subject', ''))[:60]}"
		selection_options.append(label)

	selected_label = st.selectbox("Select a ticket", options=selection_options, index=0)
	selected_index = selection_options.index(selected_label) if selection_options else -1

	ticket_row = df.iloc[selected_index] if selected_index >= 0 else None
	ticket_body = str(ticket_row.get("body", "")) if ticket_row is not None else ""

	st.subheader("Ticket Body")
	st.write(ticket_body or "(empty)")

	if "draft_reply" not in st.session_state:
		st.session_state.draft_reply = ""
	if "summary_bullets" not in st.session_state:
		st.session_state.summary_bullets = []
	if "intent_result" not in st.session_state:
		st.session_state.intent_result = None

	model = AICopilotModel()

	if st.button("Generate AI Assist", type="primary"):
		with st.spinner("Thinking..."):
			bullets = model.summarize_ticket(ticket_body, kb_text)
			intent = model.classify_intent(ticket_body)
			reply = model.draft_reply(ticket_body, kb_text, intent.label)
			st.session_state.summary_bullets = bullets
			st.session_state.intent_result = intent
			st.session_state.draft_reply = reply

	# Results
	if st.session_state.summary_bullets:
		st.subheader("Summary")
		for b in st.session_state.summary_bullets:
			st.markdown(f"- {b}")

	if isinstance(st.session_state.intent_result, IntentResult):
		st.subheader("Intent Classification")
		st.write(
			f"**Label**: `{st.session_state.intent_result.label}` | **Confidence**: {st.session_state.intent_result.confidence:.2f}"
		)

	st.subheader("Draft Reply")
	st.session_state.draft_reply = st.text_area(
		"Edit your reply before sending:",
		value=st.session_state.draft_reply,
		height=260,
		key="draft_reply_textarea",
	)

	col1, col2 = st.columns(2)
	with col1:
		# Download
		filename = f"reply_ticket_{ticket_row.get('ticket_id', 'unknown')}.txt" if ticket_row is not None else "reply.txt"
		st.download_button(
			label="Download Reply",
			data=st.session_state.draft_reply or "",
			file_name=filename,
			mime="text/plain",
			type="primary",
		)
	with col2:
		# Copy to Clipboard via JS
		escaped = (st.session_state.draft_reply or "").replace("\\", "\\\\").replace("`", "\\`").replace("\n", "\\n")
		copy_js = f"""
		<script>
		function copyToClipboard() {{
			const text = `{escaped}`;
			navigator.clipboard.writeText(text);
		}}
		</script>
		<button onclick="copyToClipboard()">Copy Reply</button>
		"""
		st.markdown(copy_js, unsafe_allow_html=True)

# Footer
st.divider()
st.caption("Blue Canary AI Copilot — built with Streamlit")
