import os
import re
import textwrap
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

try:
	from dotenv import load_dotenv  # type: ignore
	load_dotenv()
except Exception:
	pass

# Optional imports; guarded at runtime
try:
	from openai import OpenAI  # type: ignore
except Exception:  # pragma: no cover
	OpenAI = None  # type: ignore

try:
	import anthropic  # type: ignore
except Exception:  # pragma: no cover
	anthropic = None  # type: ignore


@dataclass
class IntentResult:
	label: str
	confidence: float


class AICopilotModel:
	"""AI helper with pluggable providers (OpenAI, Anthropic) and a local fallback."""

	def __init__(self) -> None:
		self.openai_api_key = os.getenv("OPENAI_API_KEY")
		self.anthropic_api_key = os.getenv("ANTHROPIC_API_KEY")
		self.openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
		self.anthropic_model = os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest")

		self._openai_client = None
		if self.openai_api_key and OpenAI is not None:
			try:
				self._openai_client = OpenAI(api_key=self.openai_api_key)
			except Exception:
				self._openai_client = None

		self._anthropic_client = None
		if self.anthropic_api_key and anthropic is not None:
			try:
				self._anthropic_client = anthropic.Anthropic(api_key=self.anthropic_api_key)
			except Exception:
				self._anthropic_client = None

	# ----------------------- Public API -----------------------
	def summarize_ticket(self, ticket_text: str, kb_text: Optional[str] = None) -> List[str]:
		if self._openai_client:
			return self._summarize_with_openai(ticket_text, kb_text)
		if self._anthropic_client:
			return self._summarize_with_anthropic(ticket_text, kb_text)
		return self._summarize_locally(ticket_text)

	def classify_intent(self, ticket_text: str) -> IntentResult:
		if self._openai_client:
			return self._classify_with_openai(ticket_text)
		if self._anthropic_client:
			return self._classify_with_anthropic(ticket_text)
		return self._classify_locally(ticket_text)

	def draft_reply(self, ticket_text: str, kb_text: str, intent_label: str) -> str:
		if self._openai_client:
			return self._reply_with_openai(ticket_text, kb_text, intent_label)
		if self._anthropic_client:
			return self._reply_with_anthropic(ticket_text, kb_text, intent_label)
		return self._reply_locally(ticket_text, kb_text, intent_label)

	# ----------------------- Providers -----------------------
	def _summarize_with_openai(self, ticket_text: str, kb_text: Optional[str]) -> List[str]:
		system = (
			"You are a helpful support copilot. Summarize the given support ticket "
			"into 2-3 concise bullet points."
		)
		user = f"Ticket:\n{ticket_text}\n\nKnowledge base (optional):\n{kb_text or ''}\n\nReturn only bullets."
		try:
			resp = self._openai_client.chat.completions.create(
				model=self.openai_model,
				messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
				temperature=0.3,
			)
			content = resp.choices[0].message.content or ""
			bullets = [line.strip("- • ") for line in content.splitlines() if line.strip()]
			return bullets[:3]
		except Exception:
			return self._summarize_locally(ticket_text)

	def _summarize_with_anthropic(self, ticket_text: str, kb_text: Optional[str]) -> List[str]:
		system = (
			"You are a helpful support copilot. Summarize the given support ticket "
			"into 2-3 concise bullet points."
		)
		user = f"Ticket:\n{ticket_text}\n\nKnowledge base (optional):\n{kb_text or ''}\n\nReturn only bullets."
		try:
			resp = self._anthropic_client.messages.create(
				model=self.anthropic_model,
				max_tokens=300,
				system=system,
				messages=[{"role": "user", "content": user}],
				temperature=0.3,
			)
			content = "".join([b.get("text", "") for b in resp.content if isinstance(b, dict)]) if hasattr(resp, "content") else str(resp)
			bullets = [line.strip("- • ") for line in content.splitlines() if line.strip()]
			return bullets[:3]
		except Exception:
			return self._summarize_locally(ticket_text)

	def _classify_with_openai(self, ticket_text: str) -> IntentResult:
		labels = ["billing", "installation", "bug", "feature-request", "account", "other"]
		system = (
			"Classify the user's support ticket into one of: "
			+ ", ".join(labels)
			+ ". Return JSON: {label: string, confidence: 0..1}."
		)
		try:
			resp = self._openai_client.chat.completions.create(
				model=self.openai_model,
				messages=[{"role": "system", "content": system}, {"role": "user", "content": ticket_text}],
				temperature=0,
			)
			content = resp.choices[0].message.content or ""
			match = re.search(r"\{[^}]*\}", content)
			if match:
				import json
				data = json.loads(match.group(0))
				return IntentResult(label=str(data.get("label", "other")), confidence=float(data.get("confidence", 0.5)))
		except Exception:
			pass
		return self._classify_locally(ticket_text)

	def _classify_with_anthropic(self, ticket_text: str) -> IntentResult:
		labels = ["billing", "installation", "bug", "feature-request", "account", "other"]
		system = (
			"Classify the user's support ticket into one of: "
			+ ", ".join(labels)
			+ ". Return JSON: {label: string, confidence: 0..1}."
		)
		try:
			resp = self._anthropic_client.messages.create(
				model=self.anthropic_model,
				max_tokens=200,
				system=system,
				messages=[{"role": "user", "content": ticket_text}],
				temperature=0,
			)
			content = "".join([b.get("text", "") for b in resp.content if isinstance(b, dict)]) if hasattr(resp, "content") else str(resp)
			match = re.search(r"\{[^}]*\}", content)
			if match:
				import json
				data = json.loads(match.group(0))
				return IntentResult(label=str(data.get("label", "other")), confidence=float(data.get("confidence", 0.5)))
		except Exception:
			pass
		return self._classify_locally(ticket_text)

	def _reply_with_openai(self, ticket_text: str, kb_text: str, intent_label: str) -> str:
		system = (
			"You are a professional support agent. Draft a concise, empathetic reply. "
			"Use knowledge base facts when applicable. Keep it actionable."
		)
		user = f"Intent: {intent_label}\nKnowledge base:\n{kb_text}\n\nTicket:\n{ticket_text}\n\nReply:"
		try:
			resp = self._openai_client.chat.completions.create(
				model=self.openai_model,
				messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
				temperature=0.4,
			)
			return (resp.choices[0].message.content or "").strip()
		except Exception:
			return self._reply_locally(ticket_text, kb_text, intent_label)

	def _reply_with_anthropic(self, ticket_text: str, kb_text: str, intent_label: str) -> str:
		system = (
			"You are a professional support agent. Draft a concise, empathetic reply. "
			"Use knowledge base facts when applicable. Keep it actionable."
		)
		user = f"Intent: {intent_label}\nKnowledge base:\n{kb_text}\n\nTicket:\n{ticket_text}\n\nReply:"
		try:
			resp = self._anthropic_client.messages.create(
				model=self.anthropic_model,
				max_tokens=800,
				system=system,
				messages=[{"role": "user", "content": user}],
				temperature=0.4,
			)
			content = "".join([b.get("text", "") for b in resp.content if isinstance(b, dict)]) if hasattr(resp, "content") else str(resp)
			return content.strip()
		except Exception:
			return self._reply_locally(ticket_text, kb_text, intent_label)

	# ----------------------- Local Fallbacks -----------------------
	def _summarize_locally(self, ticket_text: str) -> List[str]:
		cleaned = re.sub(r"\s+", " ", ticket_text).strip()
		sentences = re.split(r"(?<=[.!?])\s+", cleaned)
		if not sentences:
			return [cleaned][:2]
		bullets = sentences[:3]
		return [s[:180] + ("…" if len(s) > 180 else "") for s in bullets]

	def _classify_locally(self, ticket_text: str) -> IntentResult:
		text = ticket_text.lower()
		# Simple keyword heuristics
		rules = {
			"billing": ["charge", "invoice", "refund", "billing", "payment"],
			"installation": ["install", "setup", "configure", "configuration", "wizard"],
			"bug": ["error", "bug", "crash", "exception", "fails", "broken"],
			"feature-request": ["feature", "request", "roadmap", "enhancement", "add support"],
			"account": ["login", "password", "account", "2fa", "verification", "reset"],
		}
		scores: Dict[str, int] = {k: 0 for k in ["billing", "installation", "bug", "feature-request", "account"]}
		for label, keywords in rules.items():
			for kw in keywords:
				if kw in text:
					scores[label] += 1
		if all(v == 0 for v in scores.values()):
			return IntentResult(label="other", confidence=0.4)
		best_label = max(scores, key=scores.get)
		total = sum(scores.values())
		confidence = float(scores[best_label]) / float(total or 1)
		confidence = 0.5 + 0.5 * confidence  # bias upward a bit
		return IntentResult(label=best_label, confidence=float(np.clip(confidence, 0.5, 0.95)))

	def _reply_locally(self, ticket_text: str, kb_text: str, intent_label: str) -> str:
		kb_hint = self._extract_kb_hint(kb_text, intent_label)
		body = textwrap.dedent(
			f"""
			Hi there,

			Thanks for reaching out! I understand you're writing about a {intent_label} matter.

			{kb_hint}

			From your message, here is what I gathered:
			- {self._summarize_locally(ticket_text)[0]}
			{('- ' + self._summarize_locally(ticket_text)[1]) if len(self._summarize_locally(ticket_text)) > 1 else ''}
			{('- ' + self._summarize_locally(ticket_text)[2]) if len(self._summarize_locally(ticket_text)) > 2 else ''}

			Next steps:
			- Please confirm any specific details I may have missed
			- If the issue persists, share screenshots/logs and your app version

			Best regards,
			Support Team
			"""
		).strip()
		# Normalize whitespace
		return re.sub(r"\n{3,}", "\n\n", body)

	def _extract_kb_hint(self, kb_text: str, intent_label: str) -> str:
		lines = [l.strip() for l in kb_text.splitlines() if l.strip()]
		candidates = [l for l in lines if intent_label.lower() in l.lower()]
		if candidates:
			return "Relevant KB note: " + candidates[0]
		# fallback: first paragraph
		paragraph = []
		for l in kb_text.splitlines():
			if l.strip():
				paragraph.append(l.strip())
			elif paragraph:
				break
		return " ".join(paragraph)[:300]


def load_kb_text(kb_path: str) -> str:
	try:
		with open(kb_path, "r", encoding="utf-8") as f:
			return f.read()
	except Exception:
		return ""
